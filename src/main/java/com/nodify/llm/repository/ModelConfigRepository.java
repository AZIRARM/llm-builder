package com.nodify.llm.repository;

import com.nodify.llm.domain.ModelConfig;
import org.springframework.data.mongodb.repository.ReactiveMongoRepository;
import reactor.core.publisher.Mono;

public interface ModelConfigRepository extends ReactiveMongoRepository<ModelConfig, String> {
    Mono<ModelConfig> findByName(String name);
    Mono<Boolean> existsByName(String name);
}
