package com.nodify.llm.service;

public final class MathUtils {

    private MathUtils() {
    }

    public static double dot(double[] a, double[] b) {
        int len = Math.min(a.length, b.length);
        double sum = 0.0;
        for (int i = 0; i < len; i++) {
            sum += a[i] * b[i];
        }
        return sum;
    }

    public static double applyActivation(double x, String activation) {
        if ("relu".equalsIgnoreCase(activation)) {
            return Math.max(0.0, x);
        }
        return Math.tanh(x);
    }

    public static double activationDerivativeFromOutput(double output, String activation) {
        if ("relu".equalsIgnoreCase(activation)) {
            return output > 0.0 ? 1.0 : 0.0;
        }
        return 1.0 - (output * output);
    }

    public static double clip(double value, double maxAbs) {
        if (maxAbs <= 0.0) {
            return value;
        }
        if (value > maxAbs) {
            return maxAbs;
        }
        if (value < -maxAbs) {
            return -maxAbs;
        }
        return value;
    }

    public static double[] softmax(double[] logits, double temperature) {
        double t = temperature <= 0.0 ? 1.0 : temperature;
        double max = Double.NEGATIVE_INFINITY;
        for (double v : logits) {
            double scaled = v / t;
            if (scaled > max) {
                max = scaled;
            }
        }
        double[] exps = new double[logits.length];
        double sum = 0.0;
        for (int i = 0; i < logits.length; i++) {
            exps[i] = Math.exp((logits[i] / t) - max);
            sum += exps[i];
        }
        for (int i = 0; i < exps.length; i++) {
            exps[i] = exps[i] / sum;
        }
        return exps;
    }
}
