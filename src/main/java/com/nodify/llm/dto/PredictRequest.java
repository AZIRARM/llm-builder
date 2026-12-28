package com.nodify.llm.dto;

import jakarta.validation.constraints.NotBlank;

public record PredictRequest(
        @NotBlank String prompt,
        Double temperature
) {
}
