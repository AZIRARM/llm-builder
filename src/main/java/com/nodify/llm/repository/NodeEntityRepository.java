package com.nodify.llm.repository;

import com.nodify.llm.domain.NodeEntity;
import org.springframework.data.mongodb.repository.ReactiveMongoRepository;
import reactor.core.publisher.Flux;
import reactor.core.publisher.Mono;

public interface NodeEntityRepository extends ReactiveMongoRepository<NodeEntity, String> {
    Flux<NodeEntity> findByModelIdOrderByLayerAscIndexInLayerAsc(String modelId);
    Mono<Void> deleteByModelId(String modelId);
}
