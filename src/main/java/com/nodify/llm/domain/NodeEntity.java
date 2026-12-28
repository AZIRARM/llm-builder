package com.nodify.llm.domain;

import org.springframework.data.annotation.Id;
import org.springframework.data.mongodb.core.index.CompoundIndex;
import org.springframework.data.mongodb.core.mapping.Document;

@Document(collection = "nodes")
@CompoundIndex(name = "model_layer_idx", def = "{'modelId': 1, 'layer': 1, 'indexInLayer': 1}")
public class NodeEntity {

    @Id
    private String id;
    private String modelId;
    private NodeRole role;
    private int layer;
    private int indexInLayer;
    private String token;
    private double[] weights;
    private double bias;

    public NodeEntity() {
    }

    public NodeEntity(String id, String modelId, NodeRole role, int layer, int indexInLayer,
                      String token, double[] weights, double bias) {
        this.id = id;
        this.modelId = modelId;
        this.role = role;
        this.layer = layer;
        this.indexInLayer = indexInLayer;
        this.token = token;
        this.weights = weights;
        this.bias = bias;
    }

    public String getId() {
        return id;
    }

    public void setId(String id) {
        this.id = id;
    }

    public String getModelId() {
        return modelId;
    }

    public void setModelId(String modelId) {
        this.modelId = modelId;
    }

    public NodeRole getRole() {
        return role;
    }

    public void setRole(NodeRole role) {
        this.role = role;
    }

    public int getLayer() {
        return layer;
    }

    public void setLayer(int layer) {
        this.layer = layer;
    }

    public int getIndexInLayer() {
        return indexInLayer;
    }

    public void setIndexInLayer(int indexInLayer) {
        this.indexInLayer = indexInLayer;
    }

    public String getToken() {
        return token;
    }

    public void setToken(String token) {
        this.token = token;
    }

    public double[] getWeights() {
        return weights;
    }

    public void setWeights(double[] weights) {
        this.weights = weights;
    }

    public double getBias() {
        return bias;
    }

    public void setBias(double bias) {
        this.bias = bias;
    }
}
