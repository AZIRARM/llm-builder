package com.nodify.llm.controller;

import com.nodify.llm.domain.BiasInitStrategy;
import com.nodify.llm.domain.WeightInitStrategy;
import com.nodify.llm.dto.CloneModelRequest;
import com.nodify.llm.dto.CreateModelRequest;
import com.nodify.llm.service.ModelService;
import org.springframework.stereotype.Controller;
import org.springframework.ui.Model;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.server.ServerWebExchange;
import reactor.core.publisher.Mono;

import java.util.Arrays;
import java.util.List;

@Controller
public class WebController {

    private final ModelService modelService;

    public WebController(ModelService modelService) {
        this.modelService = modelService;
    }

    @GetMapping("/")
    public Mono<String> index(Model model) {
        return modelService.listModels()
                .collectList()
                .doOnNext(models -> model.addAttribute("models", models))
                .thenReturn("index");
    }

    @GetMapping("/training")
    public Mono<String> trainingPage(Model model) {
        return modelService.listModels()
                .collectList()
                .doOnNext(models -> model.addAttribute("models", models))
                .thenReturn("training");
    }

    @GetMapping("/models/new")
    public Mono<String> newModelForm(Model model) {
        model.addAttribute("weightStrategies", WeightInitStrategy.values());
        model.addAttribute("biasStrategies", BiasInitStrategy.values());
        return Mono.just("model-form");
    }

    @PostMapping("/models")
    public Mono<String> createModel(ServerWebExchange exchange) {
        return exchange.getFormData().flatMap(form -> {
            String name = defaultString(form.getFirst("name"), "").trim();
            if (name.isEmpty()) {
                return Mono.error(new IllegalArgumentException("Le nom du modèle est obligatoire"));
            }
            String layerSizesRaw = defaultString(form.getFirst("layerSizes"), "256");
            String activation = defaultString(form.getFirst("activation"), "tanh");
            double learningRate = parseDouble(form.getFirst("learningRate"), 0.01);
            int embeddingDim = parseInt(form.getFirst("embeddingDim"), 64);
            WeightInitStrategy weightInit = parseEnum(
                    WeightInitStrategy.class,
                    form.getFirst("weightInitStrategy"),
                    WeightInitStrategy.XAVIER_UNIFORM
            );
            BiasInitStrategy biasInit = parseEnum(
                    BiasInitStrategy.class,
                    form.getFirst("biasInitStrategy"),
                    BiasInitStrategy.ZERO
            );
            String vocabRaw = defaultString(form.getFirst("vocab"), "");

            List<Integer> layers = Arrays.stream(layerSizesRaw.split(","))
                    .map(String::trim)
                    .filter(s -> !s.isEmpty())
                    .map(Integer::parseInt)
                    .toList();

            List<String> vocabList = Arrays.stream(vocabRaw.split(","))
                    .map(String::trim)
                    .filter(s -> !s.isEmpty())
                    .toList();

            return modelService.createModel(new CreateModelRequest(
                    name, layers, activation, learningRate, embeddingDim,
                    weightInit, biasInit, vocabList
            )).map(created -> "redirect:/models/" + created.getId());
        });
    }

    @GetMapping("/models/{id}")
    public Mono<String> modelDetail(@PathVariable String id, Model model) {
        return modelService.getModel(id)
                .doOnNext(config -> model.addAttribute("model", config))
                .thenReturn("model-detail");
    }

    @PostMapping("/models/{id}/clone")
    public Mono<String> cloneModel(@PathVariable String id, ServerWebExchange exchange) {
        return exchange.getFormData().flatMap(form -> {
            String name = defaultString(form.getFirst("name"), "").trim();
            if (name.isEmpty()) {
                return Mono.error(new IllegalArgumentException("Le nom du clone est obligatoire"));
            }
            String lrRaw = form.getFirst("learningRate");
            Double lr = (lrRaw == null || lrRaw.isBlank()) ? null : Double.parseDouble(lrRaw);
            return modelService.cloneModel(id, new CloneModelRequest(name, lr))
                    .map(cloned -> "redirect:/models/" + cloned.getId());
        });
    }

    @PostMapping("/models/{id}/delete")
    public Mono<String> deleteModel(@PathVariable String id) {
        return modelService.deleteModel(id).thenReturn("redirect:/");
    }

    @GetMapping("/models/{id}/nodes")
    public Mono<String> modelNodes(@PathVariable String id, Model model) {
        return modelService.getModel(id)
                .zipWith(modelService.getNodes(id).collectList())
                .doOnNext(tuple -> {
                    model.addAttribute("model", tuple.getT1());
                    model.addAttribute("nodes", tuple.getT2());
                })
                .thenReturn("nodes");
    }

    @GetMapping("/models/{id}/predict")
    public Mono<String> predictPage(@PathVariable String id, Model model) {
        return modelService.getModel(id)
                .doOnNext(config -> model.addAttribute("model", config))
                .thenReturn("predict");
    }

    @PostMapping("/models/{id}/predict")
    public Mono<String> runPredict(@PathVariable String id, ServerWebExchange exchange, Model model) {
        return exchange.getFormData().flatMap(form -> {
            String prompt = defaultString(form.getFirst("prompt"), "");
            double temperature = parseDouble(form.getFirst("temperature"), 1.0);
            return modelService.getModel(id)
                    .zipWith(modelService.predict(id, prompt, temperature))
                    .doOnNext(tuple -> {
                        model.addAttribute("model", tuple.getT1());
                        model.addAttribute("prompt", prompt);
                        model.addAttribute("temperature", temperature);
                        model.addAttribute("result", tuple.getT2());
                    })
                    .thenReturn("predict");
        });
    }

    private String defaultString(String value, String fallback) {
        return (value == null || value.isBlank()) ? fallback : value;
    }

    private double parseDouble(String value, double fallback) {
        return (value == null || value.isBlank()) ? fallback : Double.parseDouble(value);
    }

    private int parseInt(String value, int fallback) {
        return (value == null || value.isBlank()) ? fallback : Integer.parseInt(value);
    }

    private <E extends Enum<E>> E parseEnum(Class<E> type, String value, E fallback) {
        if (value == null || value.isBlank()) {
            return fallback;
        }
        return Enum.valueOf(type, value.trim());
    }
}
