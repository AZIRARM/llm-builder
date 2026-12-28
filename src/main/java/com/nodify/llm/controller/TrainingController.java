package com.nodify.llm.controller;

import com.nodify.llm.dto.PredictRequest;
import com.nodify.llm.dto.PredictResponse;
import com.nodify.llm.dto.TrainRequest;
import com.nodify.llm.dto.TrainResponse;
import com.nodify.llm.service.TrainingService;
import jakarta.validation.Valid;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;
import reactor.core.publisher.Mono;

@RestController
@RequestMapping("/api/training")
public class TrainingController {

    private final TrainingService trainingService;

    public TrainingController(TrainingService trainingService) {
        this.trainingService = trainingService;
    }

    @PostMapping("/{modelId}/train")
    public Mono<TrainResponse> train(@PathVariable String modelId,
                                     @Valid @RequestBody TrainRequest request) {
        return trainingService.train(modelId, request);
    }

    @PostMapping("/{modelId}/test")
    public Mono<PredictResponse> test(@PathVariable String modelId,
                                      @Valid @RequestBody PredictRequest request) {
        double temp = request.temperature() != null ? request.temperature() : 1.0;
        return trainingService.testModel(modelId, request.prompt(), temp);
    }
}
