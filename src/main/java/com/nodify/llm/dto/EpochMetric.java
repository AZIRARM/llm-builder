package com.nodify.llm.dto;

public record EpochMetric(
        int epoch,
        double loss,
        double accuracy,
        long durationMs
) {
}
