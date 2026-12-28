package com.nodify.llm.dto;

import jakarta.validation.Valid;
import jakarta.validation.constraints.NotEmpty;
import jakarta.validation.constraints.Positive;

import java.util.List;

public record TrainRequest(
        @NotEmpty List<@Valid TrainingSample> samples,
        @Positive int epochs,
        Double learningRate,
        Double temperature,
        Integer batchSize,
        Boolean shuffle,
        Double gradientClip,
        Long seed,
        Integer persistEveryEpochs
) {
}
