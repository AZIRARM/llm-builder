package com.nodify.llm.dto;

import jakarta.validation.constraints.NotBlank;

public record TrainingSample(
        @NotBlank String prompt,
        @NotBlank String targetToken,
        Double weight
) {
}
