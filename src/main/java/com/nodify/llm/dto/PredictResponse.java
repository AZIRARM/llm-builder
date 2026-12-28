package com.nodify.llm.dto;

import java.util.List;
import java.util.Map;

public record PredictResponse(
        String modelId,
        List<String> tokens,
        String nextToken,
        Map<String, Double> probabilities
) {
}
