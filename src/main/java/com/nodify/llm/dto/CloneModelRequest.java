package com.nodify.llm.dto;

import jakarta.validation.constraints.NotBlank;

public record CloneModelRequest(
        @NotBlank String name,
        Double learningRate
) {
}
