package com.nodify.llm.dto;

import com.nodify.llm.domain.BiasInitStrategy;
import com.nodify.llm.domain.WeightInitStrategy;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotEmpty;
import jakarta.validation.constraints.Positive;

import java.util.List;

public record CreateModelRequest(
        @NotBlank String name,
        @NotEmpty List<Integer> layerSizes,
        String activation,
        @Positive double learningRate,
        @Positive int embeddingDim,
        WeightInitStrategy weightInitStrategy,
        BiasInitStrategy biasInitStrategy,
        List<String> vocab
) {
}
