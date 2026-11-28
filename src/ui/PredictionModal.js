import { forwardPass } from '../propagation/forward.js';

export class PredictionModal {
    constructor(network, uiController) {
        this.network = network;
        this.ui = uiController;

        this.dom = {
            modal: document.getElementById('modal-prediction'),
            btnClose: document.getElementById('btn-close-modal'),
            btnPredict: document.getElementById('btn-modal-predict'),
            toggleNormalize: document.getElementById('modal-toggle-normalize'),
            inputsContainer: document.getElementById('modal-inputs-container'),
            outputsContainer: document.getElementById('modal-outputs-container')
        };

        this.imageData = null; // Float32Array procesada
        this.isImageMode = false;

        this.initListeners();
    }

    initListeners() {
        if (!this.dom.modal) return;
        this.dom.btnClose.addEventListener('click', () => this.close());
        this.dom.btnPredict.addEventListener('click', () => this.executeInference());
    }

    open() {
        this.isImageMode = this._isImageMode();
        this.dom.modal.classList.remove('hidden');
        if (this.isImageMode) {
            this.buildImageForm();
        } else {
            if (!this.ui.datasetDiagnostics) {
                alert('No hay configuraciones de datos activas. Carga y mapea un CSV primero.');
                this.close();
                return;
            }
            this.buildDynamicForm();
        }
        this.clearResults();
    }

    close() {
        this.dom.modal.classList.add('hidden');
    }

    clearResults() {
        this.dom.outputsContainer.innerHTML = '<p class="text-xs text-slate-500 italic text-center py-2">Ingresa datos y presiona calcular...</p>';
    }

    _isImageMode() {
        return Array.isArray(this.network.inputShape) && this.network.inputShape.length === 3;
    }

    // ---------- MODO IMAGEN ----------
    buildImageForm() {
        this.dom.inputsContainer.innerHTML = '';
        const group = document.createElement('div');
        group.className = 'bg-slate-950/30 border border-slate-800/40 p-2.5 rounded-lg space-y-2';
        group.innerHTML = `
            <label class="block text-[11px] text-slate-400 font-medium">Selecciona una imagen</label>
            <input type="file" id="modal-image-input" accept="image/*" class="w-full text-xs text-slate-300 file:mr-2 file:py-1 file:px-2 file:rounded file:border-0 file:bg-indigo-600 file:text-white">
            <div id="modal-image-preview" class="flex items-center justify-center h-32 bg-slate-950/50 border border-slate-800 rounded"></div>
        `;
        this.dom.inputsContainer.appendChild(group);

        const fileInput = document.getElementById('modal-image-input');
        fileInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) this._loadImage(e.target.files[0]);
        });
    }

    async _loadImage(file) {
        const preview = document.getElementById('modal-image-preview');
        const shape = this.network.inputShape; // [channels, H, W]
        const channels = shape[0];
        const size = shape[1];

        const img = new Image();
        const url = URL.createObjectURL(file);
        img.onload = () => {
            const canvas = document.createElement('canvas');
            canvas.width = size;
            canvas.height = size;
            const ctx = canvas.getContext('2d');
            ctx.drawImage(img, 0, 0, size, size);
            const imageData = ctx.getImageData(0, 0, size, size);
            const pixels = imageData.data;
            const out = new Float32Array(size * size * channels);
            for (let i = 0; i < size * size; i++) {
                const r = pixels[i * 4] / 255;
                const g = pixels[i * 4 + 1] / 255;
                const b = pixels[i * 4 + 2] / 255;
                if (channels === 1) {
                    out[i] = 0.299 * r + 0.587 * g + 0.114 * b;
                } else {
                    out[i * 3] = r;
                    out[i * 3 + 1] = g;
                    out[i * 3 + 2] = b;
                }
            }
            this.imageData = out;

            // Preview
            preview.innerHTML = '';
            const previewCanvas = document.createElement('canvas');
            previewCanvas.width = size;
            previewCanvas.height = size;
            const pCtx = previewCanvas.getContext('2d');
            const previewData = pCtx.createImageData(size, size);
            for (let i = 0; i < size * size; i++) {
                if (channels === 1) {
                    const v = Math.round(out[i] * 255);
                    previewData.data[i * 4] = v;
                    previewData.data[i * 4 + 1] = v;
                    previewData.data[i * 4 + 2] = v;
                } else {
                    previewData.data[i * 4] = Math.round(out[i * 3] * 255);
                    previewData.data[i * 4 + 1] = Math.round(out[i * 3 + 1] * 255);
                    previewData.data[i * 4 + 2] = Math.round(out[i * 3 + 2] * 255);
                }
                previewData.data[i * 4 + 3] = 255;
            }
            pCtx.putImageData(previewData, 0, 0);
            previewCanvas.style.width = '100%';
            previewCanvas.style.height = '100%';
            previewCanvas.style.objectFit = 'contain';
            preview.appendChild(previewCanvas);
            URL.revokeObjectURL(url);
        };
        img.src = url;
    }

    executeInference() {
        if (this.isImageMode) {
            if (!this.imageData) {
                alert('Selecciona una imagen primero.');
                return;
            }
            const originalTrainingFlag = this.network.isTraining;
            this.network.isTraining = false;
            const outputActivations = forwardPass(this.network, Array.from(this.imageData));
            this.network.isTraining = originalTrainingFlag;
            this.renderImageResults(outputActivations);
        } else {
            this._executeTabularInference();
        }
    }

    renderImageResults(outputs) {
        this.dom.outputsContainer.innerHTML = '';
        const classes = this.network.imageClasses || outputs.map((_, i) => `Clase ${i}`);
        const maxIndex = outputs.indexOf(Math.max(...outputs));

        outputs.forEach((value, idx) => {
            const percentage = Math.max(0, Math.min(100, value * 100));
            const name = classes[idx] || `Clase ${idx}`;
            const isTop = idx === maxIndex;

            const row = document.createElement('div');
            row.className = `p-2.5 rounded-lg border transition-all ${isTop ? 'bg-indigo-950/40 border-indigo-500/60' : 'bg-slate-950/20 border-slate-800/60'}`;

            row.innerHTML = `
                <div class="flex justify-between text-xs mb-1">
                    <span class="text-slate-300 flex items-center gap-1">
                        ${isTop ? '🏆 ' : ''}${name}
                    </span>
                    <span class="font-mono text-slate-400">
                        ${value.toFixed(4)} (${percentage.toFixed(1)}%)
                    </span>
                </div>
                <div class="w-full bg-slate-950 h-1.5 rounded-full overflow-hidden">
                    <div class="h-full transition-all duration-300 ${isTop ? 'bg-indigo-500' : 'bg-slate-700'}" style="width: ${percentage}%"></div>
                </div>
            `;
            this.dom.outputsContainer.appendChild(row);
        });
    }

    // ---------- MODO TABULAR (original) ----------
    buildDynamicForm() {
        this.dom.inputsContainer.innerHTML = '';

        const allColumns = Object.values(this.ui.datasetDiagnostics);

        const inputColumns = allColumns.filter(col => col.role === 'input');

        inputColumns.forEach(col => {
            const group = document.createElement('div');
            group.className = 'bg-slate-950/30 border border-slate-800/40 p-2.5 rounded-lg space-y-1';

            if (col.isFullyNumeric) {
                group.innerHTML = `
                    <label class="block text-[11px] text-slate-400 font-medium truncate" title="${col.name}">
                        ${col.name}
                    </label>
                    <input type="number" 
                           data-col-name="${col.name}" 
                           data-type="numeric"
                           step="any" 
                           value="${((col.min + col.max) / 2).toFixed(2)}" 
                           class="modal-input-field w-full bg-slate-900 border border-slate-700/60 rounded p-1 text-xs text-white font-mono focus:outline-none focus:border-indigo-500"
                    />
                    <span class="block text-[9px] text-slate-500 font-mono">Rango: [${col.min}, ${col.max}]</span>
                `;
            } 
            else {
                const optionsHTML = col.uniqueValues.map(val => `<option value="${val}">${val}</option>`).join('');
                group.innerHTML = `
                    <label class="block text-[11px] text-slate-400 font-medium truncate" title="${col.name}">
                        ${col.name}
                    </label>
                    <select data-col-name="${col.name}" data-type="categorical" class="modal-input-field w-full bg-slate-900 border border-slate-700/60 rounded p-1 text-xs text-white focus:outline-none focus:border-indigo-500">
                        ${optionsHTML}
                    </select>
                    <span class="block text-[9px] text-slate-500 font-mono">Categorías: ${col.uniqueValues.length}</span>
                `;
            }

            this.dom.inputsContainer.appendChild(group);
        });
    }

    _executeTabularInference() {
        const inputFields = document.querySelectorAll('.modal-input-field');
        const finalInputVector = [];
        const shouldNormalize = this.dom.toggleNormalize.checked;

        for (let field of inputFields) {
            const colName = field.getAttribute('data-col-name');
            const type = field.getAttribute('data-type');
            const col = this.ui.datasetDiagnostics[colName];

            if (type === 'numeric') {
                const num = parseFloat(field.value);
                if (isNaN(num)) {
                    alert('Por favor, ingresa valores numéricos válidos en todos los campos.');
                    return;
                }

                const range = col.max - col.min;
                const normType = col.normalization;

                if (range === 0) {
                    finalInputVector.push(0);
                } else if (shouldNormalize && normType === 'minmax_0_1') {
                    finalInputVector.push((num - col.min) / range);
                } else if (shouldNormalize && normType === 'minmax_1_1') {
                    finalInputVector.push(2 * ((num - col.min) / range) - 1);
                } else {
                    finalInputVector.push(num);
                }
            }
            else if (col.uniqueValues.length === 2) {
                const cellValue = field.value;
                const numericRepresentation = (cellValue === col.uniqueValues[0]) ? 0 : 1;
                finalInputVector.push(numericRepresentation);
            } 
            else {
                const cellValue = field.value;
                const oneHotVector = new Array(col.uniqueValues.length).fill(0);
                const categoryIdx = col.uniqueValues.indexOf(cellValue);
                if (categoryIdx !== -1) {
                    oneHotVector[categoryIdx] = 1;
                }
                finalInputVector.push(...oneHotVector);
            }
        }

        const originalTrainingFlag = this.network.isTraining;
        this.network.isTraining = false;
        
        const outputActivations = forwardPass(this.network, finalInputVector);
        
        this.network.isTraining = originalTrainingFlag;

        this.renderResults(outputActivations);
    }

    renderResults(outputs) {
        this.dom.outputsContainer.innerHTML = '';
        
        const allColumns = Object.values(this.ui.datasetDiagnostics);
        const targetCol = allColumns.find(col => col.role === 'output');

        let classNames = [];
        if (targetCol) {
            classNames = targetCol.uniqueValues;
        } else {
            classNames = outputs.map((_, i) => `Salida Neurona ${i}`);
        }

        const maxIndex = outputs.indexOf(Math.max(...outputs));

        outputs.forEach((value, idx) => {
            const percentage = Math.max(0, Math.min(100, value * 100));
            const name = classNames[idx] || `Clase ${idx}`;

            const row = document.createElement('div');
            row.className = `p-2.5 rounded-lg border transition-all bg-slate-950/20 border-slate-800/60`;

            row.innerHTML = `
                <div class="flex justify-between text-xs mb-1">
                    <span class="text-slate-300 flex items-center gap-1">
                        ${name}
                    </span>
                    <span class="font-mono text-slate-400">
                        ${value.toFixed(4)} (${percentage.toFixed(1)}%)
                    </span>
                </div>
                <div class="w-full bg-slate-950 h-1.5 rounded-full overflow-hidden">
                    <div class="h-full transition-all duration-300 bg-slate-700" style="width: ${percentage}%"></div>
                </div>
            `;
            this.dom.outputsContainer.appendChild(row);
        });
    }
}