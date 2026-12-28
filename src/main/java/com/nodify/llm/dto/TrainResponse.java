package com.nodify.llm.dto;

import java.util.List;

public record TrainResponse(
        String modelId,
        String modelName,
        int epochsCompleted,
        double initialLoss,
        double finalLoss,
        double finalAccuracy,
        boolean persisted,
        List<EpochMetric> metrics
) {
}
