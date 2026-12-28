package com.nodify.llm.controller;

import com.nodify.llm.domain.ModelConfig;
import com.nodify.llm.domain.NodeEntity;
import com.nodify.llm.dto.CloneModelRequest;
import com.nodify.llm.dto.CreateModelRequest;
import com.nodify.llm.dto.PredictRequest;
import com.nodify.llm.dto.PredictResponse;
import com.nodify.llm.service.ModelService;
import jakarta.validation.Valid;
import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.DeleteMapping;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.PutMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.ResponseStatus;
import org.springframework.web.bind.annotation.RestController;
import reactor.core.publisher.Flux;
import reactor.core.publisher.Mono;

import java.util.List;

@RestController
@RequestMapping("/api/models")
public class ModelController {

    private final ModelService modelService;

    public ModelController(ModelService modelService) {
        this.modelService = modelService;
    }

    @GetMapping
    public Flux<ModelConfig> listModels() {
        return modelService.listModels();
    }

    @GetMapping("/{id}")
    public Mono<ModelConfig> getModel(@PathVariable String id) {
        return modelService.getModel(id);
    }

    @GetMapping("/by-name/{name}")
    public Mono<ModelConfig> getModelByName(@PathVariable String name) {
        return modelService.getModelByName(name);
    }

    @PostMapping
    @ResponseStatus(HttpStatus.CREATED)
    public Mono<ModelConfig> createModel(@Valid @RequestBody CreateModelRequest request) {
        return modelService.createModel(request);
    }

    @PostMapping("/{sourceId}/clone")
    @ResponseStatus(HttpStatus.CREATED)
    public Mono<ModelConfig> cloneModel(@PathVariable String sourceId,
                                        @Valid @RequestBody CloneModelRequest request) {
        return modelService.cloneModel(sourceId, request);
    }

    @DeleteMapping("/{id}")
    @ResponseStatus(HttpStatus.NO_CONTENT)
    public Mono<Void> deleteModel(@PathVariable String id) {
        return modelService.deleteModel(id);
    }

    @GetMapping("/{id}/nodes")
    public Flux<NodeEntity> getNodes(@PathVariable String id) {
        return modelService.getNodes(id);
    }

    @PutMapping("/{id}/nodes/bulk")
    public Flux<NodeEntity> bulkUpdateNodes(@PathVariable String id,
                                            @RequestBody List<NodeEntity> nodes) {
        return modelService.bulkUpdateNodes(id, nodes);
    }

    @PostMapping("/{id}/predict")
    public Mono<PredictResponse> predict(@PathVariable String id,
                                         @Valid @RequestBody PredictRequest request) {
        double temp = request.temperature() != null ? request.temperature() : 1.0;
        return modelService.predict(id, request.prompt(), temp);
    }
}
