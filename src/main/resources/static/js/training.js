(function () {
    'use strict';

    var I18N = window.__I18N || {};

    function t(key) {
        return I18N[key] !== undefined ? I18N[key] : key;
    }

    var backdrop = document.getElementById('trainModalBackdrop');
    var samplesFileInput = document.getElementById('samplesFile');

    var TRAIN_SLIDER_IDS = [
        'paramEpochs', 'paramLearningRate', 'paramBatchSize',
        'paramGradientClip', 'paramSeed', 'paramPersistEvery'
    ];

    var VALUE_FORMATTERS = {
        paramEpochs: function (v) { return v; },
        paramLearningRate: function (v) { return Number(v).toFixed(5); },
        paramTemperature: function (v) { return Number(v).toFixed(2); },
        paramBatchSize: function (v) { return v; },
        paramGradientClip: function (v) { return Number(v).toFixed(1); },
        paramSeed: function (v) { return v; },
        paramPersistEvery: function (v) { return v; }
    };

    var testUpdateTimer = null;
    var isUpdating = false;
    var trainButtonEnabled = false;

    samplesFileInput.addEventListener('change', function (e) {
        var file = e.target.files[0];
        if (!file) return;
        file.text().then(function (text) {
            document.getElementById('samplesJson').value = text;
        });
    });

    function updateSliderLabel(id) {
        var input = document.getElementById(id);
        var label = document.getElementById('val' + id.replace('param', ''));
        if (!input || !label) return;
        var fmt = VALUE_FORMATTERS[id] || function (v) { return v; };
        label.textContent = fmt(input.value);
    }

    function refreshAllSliderLabels() {
        ['paramEpochs', 'paramLearningRate', 'paramTemperature', 'paramBatchSize',
            'paramGradientClip', 'paramSeed', 'paramPersistEvery'].forEach(updateSliderLabel);
    }

    function setSectionsVisible(visible) {
        ['sectionSamples', 'sectionParams', 'sectionTest'].forEach(function (id) {
            document.getElementById(id).classList.toggle('section-hidden', !visible);
        });
    }

    function setParamsDisabled(disabled) {
        isUpdating = disabled;
        document.getElementById('sectionParams').classList.toggle('params-disabled', disabled);
        document.getElementById('globalUpdateIndicator').style.display = disabled ? 'block' : 'none';
        document.querySelectorAll('#sectionParams input, #sectionParams button').forEach(function (el) {
            el.disabled = disabled;
        });
        if (!disabled) {
            document.getElementById('btnLaunchTrain').disabled = !trainButtonEnabled;
        }
    }

    function enableTrainButton() {
        trainButtonEnabled = true;
        if (!isUpdating) {
            document.getElementById('btnLaunchTrain').disabled = false;
        }
        document.getElementById('trainStaleHint').textContent = t('training.params.staleHintChanged');
    }

    function disableTrainButtonAfterRun() {
        trainButtonEnabled = false;
        document.getElementById('btnLaunchTrain').disabled = true;
        document.getElementById('trainStaleHint').textContent = t('training.params.staleHint');
    }

    window.openTrainModal = function (id, name, lr) {
        if (!id) {
            alert(t('training.alert.missingId') + ' "' + name + '". ' + t('training.alert.checkId'));
            return;
        }
        document.getElementById('modalModelId').value = id;
        document.getElementById('modalModelName').textContent = name || '';
        document.getElementById('paramLearningRate').value = lr || 0.01;

        document.getElementById('trainStatus').style.display = 'none';
        document.getElementById('testResult').style.display = 'none';

        refreshAllSliderLabels();
        trainButtonEnabled = false;
        disableTrainButtonAfterRun();

        setSectionsVisible(true);
        setParamsDisabled(false);

        backdrop.classList.add('open');
    };

    window.closeTrainModal = function () {
        backdrop.classList.remove('open');
        setSectionsVisible(false);
        if (testUpdateTimer) { clearTimeout(testUpdateTimer); testUpdateTimer = null; }
    };

    function parseSamples(raw) {
        var parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) {
            return parsed;
        }
        if (parsed && Array.isArray(parsed.samples)) {
            return parsed.samples;
        }
        throw new Error('Le JSON doit être un tableau de samples ou un objet contenant "samples".');
    }

    function getCurrentTrainingPayload() {
        var samples = parseSamples(document.getElementById('samplesJson').value.trim());
        return {
            samples: samples,
            epochs: parseInt(document.getElementById('paramEpochs').value, 10),
            learningRate: parseFloat(document.getElementById('paramLearningRate').value),
            temperature: parseFloat(document.getElementById('paramTemperature').value),
            batchSize: parseInt(document.getElementById('paramBatchSize').value, 10),
            shuffle: document.getElementById('paramShuffle').checked,
            gradientClip: parseFloat(document.getElementById('paramGradientClip').value),
            seed: parseInt(document.getElementById('paramSeed').value, 10),
            persistEveryEpochs: parseInt(document.getElementById('paramPersistEvery').value, 10)
        };
    }

    async function runTraining() {
        var modelId = document.getElementById('modalModelId').value.trim();
        var statusBox = document.getElementById('trainStatus');
        statusBox.style.display = 'block';
        statusBox.className = 'status-box';

        if (!modelId) {
            statusBox.className = 'status-box status-error';
            statusBox.textContent = t('training.error.noModelId');
            return false;
        }

        var payload;
        try {
            payload = getCurrentTrainingPayload();
        } catch (err) {
            statusBox.className = 'status-box status-error';
            statusBox.textContent = t('training.error.invalidJson') + ' ' + err.message;
            return false;
        }

        statusBox.textContent = t('training.status.training');

        try {
            var resp = await fetch('/api/training/' + modelId + '/train', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });
            var data = await resp.json();
            if (!resp.ok) {
                throw new Error(data.message || ('HTTP error ' + resp.status));
            }
            statusBox.className = 'status-box status-ok';
            statusBox.innerHTML =
                '<strong>' + t('training.status.done') + ' (' + data.epochsCompleted + ' ' + t('training.status.epochs') + ')</strong> — ' +
                t('training.status.initialLoss') + ' <code>' + data.initialLoss.toFixed(4) + '</code> → ' +
                t('training.status.finalLoss') + ' <code>' + data.finalLoss.toFixed(4) + '</code> | ' +
                t('training.status.finalAccuracy') + ' <code>' + (data.finalAccuracy * 100).toFixed(1) + ' %</code>';
            return true;
        } catch (err) {
            statusBox.className = 'status-box status-error';
            statusBox.textContent = t('training.error.training') + ' ' + err.message;
            return false;
        }
    }

    window.launchTraining = async function () {
        if (isUpdating) return;
        setParamsDisabled(true);
        try {
            var ok = await runTraining();
            if (ok) {
                await runTest(false);
            }
        } finally {
            disableTrainButtonAfterRun();
            setParamsDisabled(false);
        }
    };

    async function runTest(showPromptMessage) {
        var modelId = document.getElementById('modalModelId').value;
        var prompt = document.getElementById('testPrompt').value.trim();
        var temperature = parseFloat(document.getElementById('paramTemperature').value) || 1.0;
        var resultBox = document.getElementById('testResult');
        resultBox.style.display = 'block';
        resultBox.className = 'status-box';

        if (!prompt) {
            resultBox.className = 'status-box status-error';
            resultBox.textContent = t('training.error.emptyPrompt');
            return;
        }

        try {
            var resp = await fetch('/api/training/' + modelId + '/test', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ prompt: prompt, temperature: temperature })
            });
            var data = await resp.json();
            if (!resp.ok) {
                throw new Error(data.message || ('HTTP error ' + resp.status));
            }
            var top = Object.entries(data.probabilities || {})
                .slice(0, 5)
                .map(function (entry) { return entry[0] + ' (' + (entry[1] * 100).toFixed(1) + '%)'; })
                .join(' · ');
            resultBox.className = 'status-box status-ok';
            resultBox.innerHTML =
                '<strong>' + t('training.status.predicted') + '</strong> <span class="badge">' + (data.nextToken || '-') + '</span>' +
                '<div class="help" style="margin-top:0.35rem;">' + t('training.status.topProbs') + ' ' + (top || t('training.status.none')) + '</div>';
        } catch (err) {
            resultBox.className = 'status-box status-error';
            resultBox.textContent = t('training.error.test') + ' ' + err.message;
        }
    }

    window.testModel = async function () {
        if (isUpdating) return;
        setParamsDisabled(true);
        try {
            await runTest(true);
        } finally {
            setParamsDisabled(false);
        }
    };

    document.addEventListener('DOMContentLoaded', function () {
        TRAIN_SLIDER_IDS.forEach(function (id) {
            var input = document.getElementById(id);
            if (!input) return;
            input.addEventListener('input', function () {
                updateSliderLabel(id);
                enableTrainButton();
            });
        });

        var tempSlider = document.getElementById('paramTemperature');
        tempSlider.addEventListener('input', function () {
            updateSliderLabel('paramTemperature');
            if (testUpdateTimer) clearTimeout(testUpdateTimer);
            testUpdateTimer = setTimeout(async function () {
                if (isUpdating) return;
                setParamsDisabled(true);
                try {
                    await runTest(true);
                } finally {
                    setParamsDisabled(false);
                }
            }, 400);
        });

        document.getElementById('paramShuffle').addEventListener('change', enableTrainButton);

        setSectionsVisible(false);
        refreshAllSliderLabels();
    });
})();