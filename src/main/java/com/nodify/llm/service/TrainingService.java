package com.nodify.llm.service;

import com.nodify.llm.domain.ModelConfig;
import com.nodify.llm.domain.NodeEntity;
import com.nodify.llm.domain.NodeRole;
import com.nodify.llm.dto.EpochMetric;
import com.nodify.llm.dto.PredictResponse;
import com.nodify.llm.dto.TrainRequest;
import com.nodify.llm.dto.TrainResponse;
import com.nodify.llm.dto.TrainingSample;
import com.nodify.llm.repository.ModelConfigRepository;
import com.nodify.llm.repository.NodeEntityRepository;
import org.springframework.stereotype.Service;
import reactor.core.publisher.Mono;

import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;

@Service
public class TrainingService {

    private final ModelService modelService;
    private final NodeEntityRepository nodeRepository;
    private final ModelConfigRepository modelConfigRepository;

    public TrainingService(
            ModelService modelService,
            NodeEntityRepository nodeRepository,
            ModelConfigRepository modelConfigRepository
    ) {
        this.modelService = modelService;
        this.nodeRepository = nodeRepository;
        this.modelConfigRepository = modelConfigRepository;
    }

    public Mono<PredictResponse> testModel(String modelId, String prompt, double temperature) {
        return modelService.predict(modelId, prompt, temperature);
    }

    public Mono<TrainResponse> train(String modelId, TrainRequest request) {
        return modelService.getModel(modelId)
                .flatMap(model -> nodeRepository.findByModelIdOrderByLayerAscIndexInLayerAsc(modelId)
                        .collectList()
                        .flatMap(allNodes -> ensureVocabularyAndNodes(model, allNodes, request)
                                .flatMap(state -> runTrainingLoop(model, state.allNodes(), request))));
    }

    private Mono<TrainingState> ensureVocabularyAndNodes(
            ModelConfig model,
            List<NodeEntity> existingNodes,
            TrainRequest request
    ) {
        List<TrainingSample> samples = request.samples() != null ? request.samples() : List.of();
        long seed = request.seed() != null ? request.seed() : 42L;
        Random initRandom = new Random(seed ^ 0x9E3779B97F4A7C15L);

        List<NodeEntity> allNodes = new ArrayList<>(existingNodes);
        Map<String, NodeEntity> inputByToken = new LinkedHashMap<>();
        Map<Integer, List<NodeEntity>> hiddenByLayer = new LinkedHashMap<>();
        List<NodeEntity> outputNodes = new ArrayList<>();

        for (NodeEntity node : allNodes) {
            if (node.getRole() == NodeRole.INPUT && node.getToken() != null) {
                inputByToken.put(node.getToken().trim().toLowerCase(), node);
            } else if (node.getRole() == NodeRole.HIDDEN) {
                hiddenByLayer.computeIfAbsent(node.getLayer(), k -> new ArrayList<>()).add(node);
            } else if (node.getRole() == NodeRole.OUTPUT) {
                outputNodes.add(node);
            }
        }

        Set<String> outputTokens = new LinkedHashSet<>();
        int maxOutputIndex = -1;
        for (NodeEntity out : outputNodes) {
            if (out.getToken() != null) {
                outputTokens.add(out.getToken().trim().toLowerCase());
            }
            if (out.getIndexInLayer() > maxOutputIndex) {
                maxOutputIndex = out.getIndexInLayer();
            }
        }

        int maxInputIndex = -1;
        for (NodeEntity in : inputByToken.values()) {
            if (in.getIndexInLayer() > maxInputIndex) {
                maxInputIndex = in.getIndexInLayer();
            }
        }

        int embeddingDim = model.getEmbeddingDim() > 0 ? model.getEmbeddingDim() : 64;
        int lastHiddenLayer = hiddenByLayer.keySet().stream().max(Integer::compareTo).orElse(0);
        int lastHiddenSize = resolveLastHiddenSize(hiddenByLayer, embeddingDim);

        Set<String> vocabSet = new LinkedHashSet<>();
        if (model.getVocab() != null) {
            for (String tok : model.getVocab()) {
                if (tok != null && !tok.isBlank()) {
                    vocabSet.add(tok.trim().toLowerCase());
                }
            }
        }

        List<String> newInputTokens = new ArrayList<>();
        List<String> newOutputTokens = new ArrayList<>();

        for (TrainingSample sample : samples) {
            for (String rawTok : modelService.tokenize(sample.prompt())) {
                String tok = normalizeToken(rawTok);
                if (!tok.isEmpty()) {
                    vocabSet.add(tok);
                    if (!inputByToken.containsKey(tok) && !newInputTokens.contains(tok)) {
                        newInputTokens.add(tok);
                    }
                }
            }
            String target = normalizeToken(sample.targetToken());
            if (!target.isEmpty()) {
                vocabSet.add(target);
                if (!outputTokens.contains(target) && !newOutputTokens.contains(target)) {
                    newOutputTokens.add(target);
                }
            }
        }

        List<NodeEntity> createdNodes = new ArrayList<>();
        double inputScale = Math.sqrt(1.0 / Math.max(1, embeddingDim));
        for (String tok : newInputTokens) {
            maxInputIndex++;
            NodeEntity inputNode = new NodeEntity();
            inputNode.setModelId(model.getId());
            inputNode.setRole(NodeRole.INPUT);
            inputNode.setLayer(0);
            inputNode.setIndexInLayer(maxInputIndex);
            inputNode.setToken(tok);
            inputNode.setBias(0.0);
            inputNode.setWeights(randomVector(embeddingDim, inputScale, initRandom));
            createdNodes.add(inputNode);
            allNodes.add(inputNode);
            inputByToken.put(tok, inputNode);
        }

        double outputScale = Math.sqrt(1.0 / Math.max(1, lastHiddenSize));
        int outputLayerIndex = lastHiddenLayer + 1;
        for (String tok : newOutputTokens) {
            maxOutputIndex++;
            NodeEntity outputNode = new NodeEntity();
            outputNode.setModelId(model.getId());
            outputNode.setRole(NodeRole.OUTPUT);
            outputNode.setLayer(outputLayerIndex);
            outputNode.setIndexInLayer(maxOutputIndex);
            outputNode.setToken(tok);
            outputNode.setBias(0.0);
            outputNode.setWeights(randomVector(lastHiddenSize, outputScale, initRandom));
            createdNodes.add(outputNode);
            allNodes.add(outputNode);
            outputTokens.add(tok);
        }

        boolean vocabChanged = !newInputTokens.isEmpty() || !newOutputTokens.isEmpty()
                || (model.getVocab() == null && !vocabSet.isEmpty())
                || (model.getVocab() != null && model.getVocab().size() != vocabSet.size());

        Mono<ModelConfig> saveModelMono = Mono.just(model);
        if (vocabChanged) {
            model.setVocab(new ArrayList<>(vocabSet));
            saveModelMono = modelConfigRepository.save(model);
        }

        Mono<Void> saveNodesMono = createdNodes.isEmpty()
                ? Mono.empty()
                : nodeRepository.saveAll(createdNodes).then();

        return saveModelMono
                .then(saveNodesMono)
                .thenReturn(new TrainingState(allNodes));
    }

    private Mono<TrainResponse> runTrainingLoop(
            ModelConfig model,
            List<NodeEntity> allNodes,
            TrainRequest request
    ) {
        double learningRate = request.learningRate() != null
                ? request.learningRate()
                : model.getLearningRate();
        double temperature = request.temperature() != null
                ? request.temperature()
                : 1.0;
        int batchSize = (request.batchSize() != null && request.batchSize() > 0)
                ? request.batchSize()
                : 1;
        boolean shuffle = request.shuffle() == null || request.shuffle();
        double gradientClip = request.gradientClip() != null
                ? request.gradientClip()
                : 1.0;
        long seed = request.seed() != null ? request.seed() : 42L;

        Map<String, NodeEntity> inputByToken = new LinkedHashMap<>();
        Map<Integer, List<NodeEntity>> hiddenByLayer = new LinkedHashMap<>();
        List<NodeEntity> outputNodes = new ArrayList<>();

        for (NodeEntity node : allNodes) {
            if (node.getRole() == NodeRole.INPUT && node.getToken() != null) {
                inputByToken.put(node.getToken().toLowerCase(), node);
            } else if (node.getRole() == NodeRole.HIDDEN) {
                hiddenByLayer.computeIfAbsent(node.getLayer(), k -> new ArrayList<>()).add(node);
            } else if (node.getRole() == NodeRole.OUTPUT) {
                outputNodes.add(node);
            }
        }

        List<Integer> layerKeys = hiddenByLayer.keySet().stream().sorted().toList();
        List<List<NodeEntity>> hiddenLayers = new ArrayList<>();
        for (Integer key : layerKeys) {
            List<NodeEntity> layerNodes = hiddenByLayer.get(key);
            layerNodes.sort(Comparator.comparingInt(NodeEntity::getIndexInLayer));
            hiddenLayers.add(layerNodes);
        }
        outputNodes.sort(Comparator.comparingInt(NodeEntity::getIndexInLayer));

        Map<String, Integer> outputIndexByToken = new LinkedHashMap<>();
        for (int i = 0; i < outputNodes.size(); i++) {
            String tok = outputNodes.get(i).getToken();
            if (tok != null) {
                outputIndexByToken.put(tok.toLowerCase(), i);
            }
        }

        Random random = new Random(seed);
        List<TrainingSample> workingSamples = new ArrayList<>(request.samples());
        List<EpochMetric> metrics = new ArrayList<>();
        double initialLoss = 0.0;
        double finalLoss = 0.0;
        double finalAccuracy = 0.0;

        for (int epoch = 1; epoch <= request.epochs(); epoch++) {
            long startMs = System.currentTimeMillis();
            if (shuffle) {
                Collections.shuffle(workingSamples, random);
            }

            double epochLossSum = 0.0;
            double epochWeightSum = 0.0;
            int correctCount = 0;
            int processedCount = 0;

            for (int i = 0; i < workingSamples.size(); i += batchSize) {
                int end = Math.min(workingSamples.size(), i + batchSize);
                List<TrainingSample> batch = workingSamples.subList(i, end);

                double[] outBiasGrads = new double[outputNodes.size()];
                double[][] outWeightGrads = new double[outputNodes.size()][];
                for (int o = 0; o < outputNodes.size(); o++) {
                    outWeightGrads[o] = new double[outputNodes.get(o).getWeights().length];
                }

                List<double[]> hiddenBiasGrads = new ArrayList<>();
                List<double[][]> hiddenWeightGrads = new ArrayList<>();
                for (List<NodeEntity> layer : hiddenLayers) {
                    hiddenBiasGrads.add(new double[layer.size()]);
                    double[][] wg = new double[layer.size()][];
                    for (int n = 0; n < layer.size(); n++) {
                        wg[n] = new double[layer.get(n).getWeights().length];
                    }
                    hiddenWeightGrads.add(wg);
                }

                Map<String, double[]> inputGrads = new LinkedHashMap<>();
                int validInBatch = 0;

                for (TrainingSample sample : batch) {
                    if (sample.targetToken() == null) {
                        continue;
                    }
                    Integer targetIdx = outputIndexByToken.get(normalizeToken(sample.targetToken()));
                    if (targetIdx == null || outputNodes.isEmpty()) {
                        continue;
                    }

                    double sampleWeight = sample.weight() != null && sample.weight() > 0.0
                            ? sample.weight()
                            : 1.0;

                    List<String> tokens = modelService.tokenize(sample.prompt());
                    Map<String, double[]> embeddings = new LinkedHashMap<>();
                    for (Map.Entry<String, NodeEntity> e : inputByToken.entrySet()) {
                        embeddings.put(e.getKey(), e.getValue().getWeights());
                    }

                    double[] h0 = modelService.averageEmbedding(tokens, embeddings, model.getEmbeddingDim());
                    List<double[]> activations = new ArrayList<>();
                    activations.add(h0);

                    double[] current = h0;
                    for (List<NodeEntity> layer : hiddenLayers) {
                        double[] next = new double[layer.size()];
                        for (int n = 0; n < layer.size(); n++) {
                            NodeEntity node = layer.get(n);
                            double z = MathUtils.dot(node.getWeights(), current) + node.getBias();
                            next[n] = MathUtils.applyActivation(z, model.getActivation());
                        }
                        activations.add(next);
                        current = next;
                    }

                    double[] logits = new double[outputNodes.size()];
                    for (int o = 0; o < outputNodes.size(); o++) {
                        NodeEntity out = outputNodes.get(o);
                        logits[o] = MathUtils.dot(out.getWeights(), current) + out.getBias();
                    }
                    double[] probs = MathUtils.softmax(logits, temperature);

                    double targetProb = Math.max(probs[targetIdx], 1e-12);
                    epochLossSum += -Math.log(targetProb) * sampleWeight;
                    epochWeightSum += sampleWeight;
                    processedCount++;
                    validInBatch++;

                    int predIdx = 0;
                    for (int o = 1; o < probs.length; o++) {
                        if (probs[o] > probs[predIdx]) {
                            predIdx = o;
                        }
                    }
                    if (predIdx == targetIdx) {
                        correctCount++;
                    }

                    double invTemp = temperature > 0.0 ? (1.0 / temperature) : 1.0;
                    double[] dLogits = new double[outputNodes.size()];
                    for (int o = 0; o < outputNodes.size(); o++) {
                        double y = (o == targetIdx) ? 1.0 : 0.0;
                        dLogits[o] = (probs[o] - y) * sampleWeight * invTemp;
                        outBiasGrads[o] += dLogits[o];
                        double[] owg = outWeightGrads[o];
                        for (int j = 0; j < Math.min(owg.length, current.length); j++) {
                            owg[j] += dLogits[o] * current[j];
                        }
                    }

                    double[] dNext = new double[current.length];
                    for (int o = 0; o < outputNodes.size(); o++) {
                        double[] ow = outputNodes.get(o).getWeights();
                        for (int j = 0; j < Math.min(dNext.length, ow.length); j++) {
                            dNext[j] += dLogits[o] * ow[j];
                        }
                    }

                    for (int l = hiddenLayers.size() - 1; l >= 0; l--) {
                        List<NodeEntity> layer = hiddenLayers.get(l);
                        double[] layerOut = activations.get(l + 1);
                        double[] layerIn = activations.get(l);
                        double[] dPrev = new double[layerIn.length];
                        double[] bg = hiddenBiasGrads.get(l);
                        double[][] wg = hiddenWeightGrads.get(l);

                        for (int n = 0; n < layer.size(); n++) {
                            double dAct = MathUtils.activationDerivativeFromOutput(layerOut[n], model.getActivation());
                            double delta = dNext[n] * dAct;
                            bg[n] += delta;
                            double[] nw = layer.get(n).getWeights();
                            double[] nwg = wg[n];
                            for (int j = 0; j < Math.min(nwg.length, layerIn.length); j++) {
                                nwg[j] += delta * layerIn[j];
                            }
                            for (int j = 0; j < Math.min(dPrev.length, nw.length); j++) {
                                dPrev[j] += delta * nw[j];
                            }
                        }
                        dNext = dPrev;
                    }

                    List<String> knownTokens = tokens.stream()
                            .map(TrainingService::normalizeToken)
                            .filter(inputByToken::containsKey)
                            .toList();
                    if (!knownTokens.isEmpty()) {
                        double scale = 1.0 / knownTokens.size();
                        for (String tok : knownTokens) {
                            double[] g = inputGrads.computeIfAbsent(tok, k -> new double[model.getEmbeddingDim()]);
                            for (int j = 0; j < Math.min(g.length, dNext.length); j++) {
                                g[j] += dNext[j] * scale;
                            }
                        }
                    }
                }

                if (validInBatch > 0) {
                    double invBatch = 1.0 / validInBatch;
                    for (int o = 0; o < outputNodes.size(); o++) {
                        NodeEntity out = outputNodes.get(o);
                        out.setBias(out.getBias() - learningRate * MathUtils.clip(outBiasGrads[o] * invBatch, gradientClip));
                        double[] w = out.getWeights();
                        double[] wg = outWeightGrads[o];
                        for (int j = 0; j < w.length; j++) {
                            w[j] -= learningRate * MathUtils.clip(wg[j] * invBatch, gradientClip);
                        }
                    }

                    for (int l = 0; l < hiddenLayers.size(); l++) {
                        List<NodeEntity> layer = hiddenLayers.get(l);
                        double[] bg = hiddenBiasGrads.get(l);
                        double[][] wg = hiddenWeightGrads.get(l);
                        for (int n = 0; n < layer.size(); n++) {
                            NodeEntity node = layer.get(n);
                            node.setBias(node.getBias() - learningRate * MathUtils.clip(bg[n] * invBatch, gradientClip));
                            double[] w = node.getWeights();
                            double[] nwg = wg[n];
                            for (int j = 0; j < w.length; j++) {
                                w[j] -= learningRate * MathUtils.clip(nwg[j] * invBatch, gradientClip);
                            }
                        }
                    }

                    for (Map.Entry<String, double[]> entry : inputGrads.entrySet()) {
                        NodeEntity embNode = inputByToken.get(entry.getKey());
                        if (embNode != null) {
                            double[] w = embNode.getWeights();
                            double[] g = entry.getValue();
                            for (int j = 0; j < Math.min(w.length, g.length); j++) {
                                w[j] -= learningRate * MathUtils.clip(g[j] * invBatch, gradientClip);
                            }
                        }
                    }
                }
            }

            double epochLoss = epochWeightSum > 0.0 ? (epochLossSum / epochWeightSum) : 0.0;
            double epochAcc = processedCount > 0 ? ((double) correctCount / processedCount) : 0.0;
            if (epoch == 1) {
                initialLoss = epochLoss;
            }
            finalLoss = epochLoss;
            finalAccuracy = epochAcc;

            metrics.add(new EpochMetric(
                    epoch,
                    epochLoss,
                    epochAcc,
                    System.currentTimeMillis() - startMs
            ));
        }

        return nodeRepository.saveAll(allNodes)
                .then(Mono.just(new TrainResponse(
                        model.getId(),
                        model.getName(),
                        request.epochs(),
                        initialLoss,
                        finalLoss,
                        finalAccuracy,
                        true,
                        metrics
                )));
    }

    private static String normalizeToken(String token) {
        return token == null ? "" : token.trim().toLowerCase();
    }

    private static int resolveLastHiddenSize(Map<Integer, List<NodeEntity>> hiddenByLayer, int fallback) {
        return hiddenByLayer.keySet().stream()
                .max(Integer::compareTo)
                .map(hiddenByLayer::get)
                .filter(list -> !list.isEmpty())
                .map(List::size)
                .orElse(fallback);
    }

    private static double[] randomVector(int size, double scale, Random random) {
        double[] vec = new double[size];
        for (int i = 0; i < size; i++) {
            vec[i] = (random.nextDouble() * 2.0 - 1.0) * scale;
        }
        return vec;
    }

    private record TrainingState(List<NodeEntity> allNodes) {
    }
}
