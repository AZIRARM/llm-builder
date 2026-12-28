package com.nodify.llm.service;

import com.nodify.llm.domain.BiasInitStrategy;
import com.nodify.llm.domain.ModelConfig;
import com.nodify.llm.domain.NodeEntity;
import com.nodify.llm.domain.NodeRole;
import com.nodify.llm.domain.WeightInitStrategy;
import com.nodify.llm.dto.CloneModelRequest;
import com.nodify.llm.dto.CreateModelRequest;
import com.nodify.llm.dto.PredictResponse;
import com.nodify.llm.repository.ModelConfigRepository;
import com.nodify.llm.repository.NodeEntityRepository;
import org.springframework.stereotype.Service;
import reactor.core.publisher.Flux;
import reactor.core.publisher.Mono;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.stream.Collectors;

@Service
public class ModelService {

    private final ModelConfigRepository modelRepository;
    private final NodeEntityRepository nodeRepository;

    public ModelService(ModelConfigRepository modelRepository, NodeEntityRepository nodeRepository) {
        this.modelRepository = modelRepository;
        this.nodeRepository = nodeRepository;
    }

    public Flux<ModelConfig> listModels() {
        return modelRepository.findAll();
    }

    public Mono<ModelConfig> getModel(String id) {
        return modelRepository.findById(id)
                .switchIfEmpty(Mono.error(new IllegalArgumentException("Model not found: " + id)));
    }

    public Mono<ModelConfig> getModelByName(String name) {
        String normalized = normalizeName(name);
        return modelRepository.findByName(normalized)
                .switchIfEmpty(Mono.error(new IllegalArgumentException("Model not found by name: " + normalized)));
    }

    public Mono<ModelConfig> createModel(CreateModelRequest request) {
        String name = normalizeName(request.name());
        if (name.isEmpty()) {
            return Mono.error(new IllegalArgumentException("Model name is required"));
        }

        return modelRepository.existsByName(name)
                .flatMap(exists -> {
                    if (exists) {
                        return Mono.error(new IllegalArgumentException("Model name already exists: " + name));
                    }
                    String activation = (request.activation() == null || request.activation().isBlank())
                            ? "tanh"
                            : request.activation();
                    WeightInitStrategy weightInit = request.weightInitStrategy() != null
                            ? request.weightInitStrategy()
                            : WeightInitStrategy.XAVIER_UNIFORM;
                    BiasInitStrategy biasInit = request.biasInitStrategy() != null
                            ? request.biasInitStrategy()
                            : BiasInitStrategy.ZERO;
                    List<String> vocab = request.vocab() == null ? List.of() : request.vocab();

                    ModelConfig model = new ModelConfig(
                            null,
                            name,
                            request.layerSizes(),
                            activation,
                            request.learningRate(),
                            request.embeddingDim(),
                            weightInit,
                            biasInit,
                            vocab
                    );
                    return modelRepository.save(model)
                            .flatMap(saved ->
                                    initializeNodes(saved)
                                            .then(Mono.just(saved))
                            );
                });
    }

    public Mono<ModelConfig> cloneModel(String sourceId, CloneModelRequest request) {
        String cloneName = normalizeName(request.name());
        if (cloneName.isEmpty()) {
            return Mono.error(new IllegalArgumentException("Clone model name is required"));
        }

        return modelRepository.existsByName(cloneName)
                .flatMap(exists -> {
                    if (exists) {
                        return Mono.error(new IllegalArgumentException("Model name already exists: " + cloneName));
                    }
                    return getModel(sourceId).flatMap(source -> {
                        double lr = request.learningRate() != null ? request.learningRate() : source.getLearningRate();
                        ModelConfig cloned = new ModelConfig(
                                null,
                                cloneName,
                                new ArrayList<>(source.getLayerSizes()),
                                source.getActivation(),
                                lr,
                                source.getEmbeddingDim(),
                                source.getWeightInitStrategy(),
                                source.getBiasInitStrategy(),
                                source.getVocab() == null ? List.of() : new ArrayList<>(source.getVocab())
                        );
                        return modelRepository.save(cloned)
                                .flatMap(savedClone -> nodeRepository.findByModelIdOrderByLayerAscIndexInLayerAsc(sourceId)
                                        .map(n -> new NodeEntity(
                                                null,
                                                savedClone.getId(),
                                                n.getRole(),
                                                n.getLayer(),
                                                n.getIndexInLayer(),
                                                n.getToken(),
                                                n.getWeights() == null ? null : Arrays.copyOf(n.getWeights(), n.getWeights().length),
                                                n.getBias()
                                        ))
                                        .as(nodeRepository::saveAll)
                                        .then(Mono.just(savedClone)));
                    });
                });
    }

    public Mono<Void> deleteModel(String id) {
        return nodeRepository.deleteByModelId(id)
                .then(modelRepository.deleteById(id));
    }

    public Flux<NodeEntity> getNodes(String modelId) {
        return getModel(modelId)
                .thenMany(nodeRepository.findByModelIdOrderByLayerAscIndexInLayerAsc(modelId));
    }

    public Flux<NodeEntity> bulkUpdateNodes(String modelId, List<NodeEntity> nodes) {
        return getModel(modelId)
                .thenMany(Flux.fromIterable(nodes))
                .doOnNext(node -> node.setModelId(modelId))
                .as(nodeRepository::saveAll);
    }

    public Mono<PredictResponse> predict(String modelId, String prompt, double temperature) {
        return getModel(modelId).flatMap(model ->
                nodeRepository.findByModelIdOrderByLayerAscIndexInLayerAsc(modelId)
                        .collectList()
                        .map(allNodes -> computePrediction(model, allNodes, prompt, temperature))
        );
    }

    public PredictResponse computePrediction(ModelConfig model, List<NodeEntity> allNodes,
                                             String prompt, double temperature) {
        Map<String, double[]> embeddings = new LinkedHashMap<>();
        Map<Integer, List<NodeEntity>> hiddenByLayer = new LinkedHashMap<>();
        List<NodeEntity> outputNodes = new ArrayList<>();

        for (NodeEntity node : allNodes) {
            if (node.getRole() == NodeRole.INPUT && node.getToken() != null) {
                embeddings.put(node.getToken().toLowerCase(), node.getWeights());
            } else if (node.getRole() == NodeRole.HIDDEN) {
                hiddenByLayer.computeIfAbsent(node.getLayer(), k -> new ArrayList<>()).add(node);
            } else if (node.getRole() == NodeRole.OUTPUT) {
                outputNodes.add(node);
            }
        }

        List<String> tokens = tokenize(prompt);
        double[] h = averageEmbedding(tokens, embeddings, model.getEmbeddingDim());

        List<Integer> layerKeys = hiddenByLayer.keySet().stream().sorted().toList();
        for (Integer layer : layerKeys) {
            List<NodeEntity> layerNodes = hiddenByLayer.get(layer);
            layerNodes.sort(Comparator.comparingInt(NodeEntity::getIndexInLayer));
            double[] next = new double[layerNodes.size()];
            for (int i = 0; i < layerNodes.size(); i++) {
                NodeEntity n = layerNodes.get(i);
                double z = MathUtils.dot(n.getWeights(), h) + n.getBias();
                next[i] = MathUtils.applyActivation(z, model.getActivation());
            }
            h = next;
        }

        outputNodes.sort(Comparator.comparingInt(NodeEntity::getIndexInLayer));
        if (outputNodes.isEmpty()) {
            return new PredictResponse(model.getId(), tokens, "", Map.of());
        }

        double[] logits = new double[outputNodes.size()];
        for (int i = 0; i < outputNodes.size(); i++) {
            NodeEntity out = outputNodes.get(i);
            logits[i] = MathUtils.dot(out.getWeights(), h) + out.getBias();
        }
        double[] probs = MathUtils.softmax(logits, temperature);

        Map<String, Double> probabilities = new LinkedHashMap<>();
        int bestIdx = 0;
        for (int i = 0; i < outputNodes.size(); i++) {
            String tok = outputNodes.get(i).getToken();
            probabilities.put(tok, probs[i]);
            if (probs[i] > probs[bestIdx]) {
                bestIdx = i;
            }
        }

        Map<String, Double> sortedProbs = probabilities.entrySet().stream()
                .sorted(Map.Entry.<String, Double>comparingByValue().reversed())
                .collect(Collectors.toMap(
                        Map.Entry::getKey,
                        Map.Entry::getValue,
                        (a, b) -> a,
                        LinkedHashMap::new
                ));

        return new PredictResponse(model.getId(), tokens, outputNodes.get(bestIdx).getToken(), sortedProbs);
    }

    private Flux<NodeEntity> initializeNodes(ModelConfig model) {
        Random random = new Random(42L);
        List<NodeEntity> toSave = new ArrayList<>();
        int embDim = model.getEmbeddingDim();
        WeightInitStrategy weightStrategy = model.getWeightInitStrategy() != null
                ? model.getWeightInitStrategy()
                : WeightInitStrategy.XAVIER_UNIFORM;
        BiasInitStrategy biasStrategy = model.getBiasInitStrategy() != null
                ? model.getBiasInitStrategy()
                : BiasInitStrategy.ZERO;
        List<String> vocab = model.getVocab() == null ? List.of() : model.getVocab();

        for (int i = 0; i < vocab.size(); i++) {
            double[] vec = initWeights(embDim, embDim, weightStrategy, random);
            toSave.add(new NodeEntity(null, model.getId(), NodeRole.INPUT, 0, i, vocab.get(i), vec, 0.0));
        }

        int fanIn = embDim;
        List<Integer> layers = model.getLayerSizes();
        for (int l = 0; l < layers.size(); l++) {
            int size = layers.get(l);
            for (int i = 0; i < size; i++) {
                double[] w = initWeights(fanIn, size, weightStrategy, random);
                double b = initBias(biasStrategy, random);
                toSave.add(new NodeEntity(null, model.getId(), NodeRole.HIDDEN, l + 1, i, null, w, b));
            }
            fanIn = size;
        }

        int outLayer = layers.size() + 1;
        for (int i = 0; i < vocab.size(); i++) {
            double[] w = initWeights(fanIn, Math.max(1, vocab.size()), weightStrategy, random);
            double b = initBias(biasStrategy, random);
            toSave.add(new NodeEntity(null, model.getId(), NodeRole.OUTPUT, outLayer, i, vocab.get(i), w, b));
        }

        return nodeRepository.saveAll(toSave);
    }

    private double[] initWeights(int fanIn, int fanOut, WeightInitStrategy strategy, Random random) {
        double[] v = new double[fanIn];
        switch (strategy) {
            case XAVIER_UNIFORM -> {
                double limit = Math.sqrt(6.0 / (fanIn + fanOut));
                for (int i = 0; i < fanIn; i++) {
                    v[i] = (random.nextDouble() * 2.0 - 1.0) * limit;
                }
            }
            case XAVIER_NORMAL -> {
                double std = Math.sqrt(2.0 / (fanIn + fanOut));
                for (int i = 0; i < fanIn; i++) {
                    v[i] = random.nextGaussian() * std;
                }
            }
            case HE_UNIFORM -> {
                double limit = Math.sqrt(6.0 / fanIn);
                for (int i = 0; i < fanIn; i++) {
                    v[i] = (random.nextDouble() * 2.0 - 1.0) * limit;
                }
            }
            case HE_NORMAL -> {
                double std = Math.sqrt(2.0 / fanIn);
                for (int i = 0; i < fanIn; i++) {
                    v[i] = random.nextGaussian() * std;
                }
            }
            case LECUN_NORMAL -> {
                double std = Math.sqrt(1.0 / fanIn);
                for (int i = 0; i < fanIn; i++) {
                    v[i] = random.nextGaussian() * std;
                }
            }
            case NORMAL -> {
                for (int i = 0; i < fanIn; i++) {
                    v[i] = random.nextGaussian() * 0.05;
                }
            }
            case UNIFORM -> {
                for (int i = 0; i < fanIn; i++) {
                    v[i] = (random.nextDouble() * 2.0 - 1.0) * 0.05;
                }
            }
            case ZERO -> Arrays.fill(v, 0.0);
        }
        return v;
    }

    private double initBias(BiasInitStrategy strategy, Random random) {
        return switch (strategy) {
            case ZERO -> 0.0;
            case CONSTANT_001 -> 0.01;
            case CONSTANT_01 -> 0.1;
            case SMALL_RANDOM -> (random.nextDouble() * 2.0 - 1.0) * 0.01;
        };
    }

    public List<String> tokenize(String prompt) {
        if (prompt == null) {
            return List.of();
        }
        String cleaned = prompt.trim();
        if (cleaned.isEmpty()) {
            return List.of();
        }
        return Arrays.asList(cleaned.split("\\s+"));
    }

    public double[] averageEmbedding(List<String> tokens, Map<String, double[]> embeddings, int dim) {
        double[] acc = new double[dim];
        int count = 0;
        for (String token : tokens) {
            double[] vec = embeddings.get(token.toLowerCase());
            if (vec != null) {
                for (int i = 0; i < Math.min(dim, vec.length); i++) {
                    acc[i] += vec[i];
                }
                count++;
            }
        }
        if (count > 0) {
            for (int i = 0; i < dim; i++) {
                acc[i] /= count;
            }
        }
        return acc;
    }

    private String normalizeName(String name) {
        return name == null ? "" : name.trim();
    }
}
