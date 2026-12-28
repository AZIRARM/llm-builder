package com.nodify.llm.domain;

import org.springframework.data.annotation.Id;
import org.springframework.data.mongodb.core.index.Indexed;
import org.springframework.data.mongodb.core.mapping.Document;

import java.util.List;

@Document(collection = "models")
public class ModelConfig {

    @Id
    private String id;
    @Indexed(unique = true)
    private String name;
    private List<Integer> layerSizes;
    private String activation;
    private double learningRate;
    private int embeddingDim;
    private WeightInitStrategy weightInitStrategy;
    private BiasInitStrategy biasInitStrategy;
    private List<String> vocab;

    public ModelConfig() {
    }

    public ModelConfig(String id, String name, List<Integer> layerSizes, String activation,
                       double learningRate, int embeddingDim,
                       WeightInitStrategy weightInitStrategy, BiasInitStrategy biasInitStrategy,
                       List<String> vocab) {
        this.id = id;
        this.name = name;
        this.layerSizes = layerSizes;
        this.activation = activation;
        this.learningRate = learningRate;
        this.embeddingDim = embeddingDim;
        this.weightInitStrategy = weightInitStrategy;
        this.biasInitStrategy = biasInitStrategy;
        this.vocab = vocab;
    }

    public String getId() {
        return id;
    }

    public void setId(String id) {
        this.id = id;
    }

    public String getName() {
        return name;
    }

    public void setName(String name) {
        this.name = name;
    }

    public List<Integer> getLayerSizes() {
        return layerSizes;
    }

    public void setLayerSizes(List<Integer> layerSizes) {
        this.layerSizes = layerSizes;
    }

    public String getActivation() {
        return activation;
    }

    public void setActivation(String activation) {
        this.activation = activation;
    }

    public double getLearningRate() {
        return learningRate;
    }

    public void setLearningRate(double learningRate) {
        this.learningRate = learningRate;
    }

    public int getEmbeddingDim() {
        return embeddingDim;
    }

    public void setEmbeddingDim(int embeddingDim) {
        this.embeddingDim = embeddingDim;
    }

    public WeightInitStrategy getWeightInitStrategy() {
        return weightInitStrategy;
    }

    public void setWeightInitStrategy(WeightInitStrategy weightInitStrategy) {
        this.weightInitStrategy = weightInitStrategy;
    }

    public BiasInitStrategy getBiasInitStrategy() {
        return biasInitStrategy;
    }

    public void setBiasInitStrategy(BiasInitStrategy biasInitStrategy) {
        this.biasInitStrategy = biasInitStrategy;
    }

    public List<String> getVocab() {
        return vocab;
    }

    public void setVocab(List<String> vocab) {
        this.vocab = vocab;
    }
}
