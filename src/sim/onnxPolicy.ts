import * as ort from 'onnxruntime-web/wasm';
import {
  POLICY_CATALOG,
  type CustomPolicyInfo,
  type InferenceBackend,
  type PolicyId,
  type PolicyTarget,
} from '../types/sim';

export const POLICY_OBS_DIM = 47;
export const POLICY_ACT_DIM = 12;
export const POLICY_LSTM_HIDDEN_DIM = 64;

export interface LstmState {
  h: Float32Array;
  c: Float32Array;
}

export function createZeroLstmState(): LstmState {
  return {
    h: new Float32Array(POLICY_LSTM_HIDDEN_DIM),
    c: new Float32Array(POLICY_LSTM_HIDDEN_DIM),
  };
}

export function cloneLstmState(state: LstmState): LstmState {
  return {
    h: new Float32Array(state.h),
    c: new Float32Array(state.c),
  };
}

export interface PolicyInferenceResult {
  action: Float32Array;
  nextState: LstmState;
  inferenceMs: number;
}

interface CustomPolicySlot {
  session: ort.InferenceSession;
  label: string;
  isRecurrent: boolean;
  inputNames: string[];
  outputNames: string[];
  obsInputName: string;
  hInputName?: string;
  cInputName?: string;
  actionOutputName: string;
  hOutputName?: string;
  cOutputName?: string;
}

function releaseSession(session: ort.InferenceSession | undefined): void {
  if (session && typeof (session as unknown as { release?: () => void }).release === 'function') {
    (session as unknown as { release: () => void }).release();
  }
}

/**
 * Manages real ONNX Runtime Web inference for the official Unitree G1
 * recurrent LSTM locomotion policy (obs[1,47], h_in[1,1,64], c_in[1,1,64])
 * as well as optional user-supplied custom ONNX policies (LSTM or feedforward MLP).
 */
export class OnnxPolicyRunner {
  private sessions: Partial<Record<PolicyId, ort.InferenceSession>> = {};
  private customSlots: Partial<Record<PolicyTarget, CustomPolicySlot>> = {};
  private backend: InferenceBackend = 'wasm';
  private initialized = false;

  getBackend(): InferenceBackend {
    return this.backend;
  }

  isReady(): boolean {
    return this.initialized;
  }

  /**
   * Loads the ONNX policy. Accepts optional preloaded byte buffers (for Node/Vitest)
   * or fetches from public `/assets/g1_rl_locomotion.onnx` in the browser.
   */
  async init(preloadedBuffers?: Partial<Record<PolicyId, Uint8Array>>): Promise<void> {
    if (this.initialized) return;

    if (typeof window !== 'undefined') {
      ort.env.wasm.wasmPaths = new URL(`${import.meta.env.BASE_URL}ort/`, document.baseURI).href;
      ort.env.wasm.numThreads = 1;
    } else {
      ort.env.wasm.numThreads = 1;
    }

    const policyIds: PolicyId[] = ['g1_rl_locomotion'];
    const selectedBackend: InferenceBackend = 'wasm';

    for (const id of policyIds) {
      const source = preloadedBuffers?.[id] ?? POLICY_CATALOG[id].onnxUrl;

      this.sessions[id] = await ort.InferenceSession.create(source as string & Uint8Array, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
    }

    this.backend = selectedBackend;
    this.initialized = true;
  }

  getPolicyDisplayInfo(
    target: PolicyTarget,
    defaultPolicyId: PolicyId
  ): { label: string; isCustom: boolean } {
    const custom = this.customSlots[target];
    if (custom) {
      return { label: custom.label, isCustom: true };
    }
    return { label: POLICY_CATALOG[defaultPolicyId].label, isCustom: false };
  }

  hasCustomPolicy(target: PolicyTarget): boolean {
    return Boolean(this.customSlots[target]);
  }

  /**
   * Loads and validates a user-uploaded custom ONNX policy (.onnx) for either
   * the primary robot or the Counterfactual Ghost Twin.
   * Supports both recurrent LSTM-64 models (obs, h_in, c_in -> action, h_out, c_out)
   * and feedforward MLP models (obs -> action) with 47-dim obs and 12-dim actions.
   */
  async loadCustomPolicy(
    label: string,
    buffer: ArrayBuffer | Uint8Array,
    target: PolicyTarget
  ): Promise<CustomPolicyInfo> {
    const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
    if (bytes.byteLength === 0) {
      throw new Error(`Invalid ONNX policy "${label}": file is empty.`);
    }

    const cleanLabel = label.trim() || 'Custom G1 ONNX Policy';
    let session: ort.InferenceSession;

    try {
      session = await ort.InferenceSession.create(bytes, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      throw new Error(
        `Invalid ONNX file "${cleanLabel}": failed to load model (${msg}). Ensure the file is a valid ONNX export.`
      );
    }

    const inputNames = [...session.inputNames];
    const outputNames = [...session.outputNames];

    if (inputNames.length === 0 || outputNames.length === 0) {
      releaseSession(session);
      throw new Error(
        `Incompatible ONNX policy "${cleanLabel}": model has no valid inputs or outputs.`
      );
    }

    const obsInputName =
      inputNames.find((n) => n === 'obs' || n === 'observation' || n === 'input') ?? inputNames[0];
    const actionOutputName =
      outputNames.find((n) => n === 'action' || n === 'actions' || n === 'output') ??
      outputNames[0];

    const isRecurrent = inputNames.length >= 3 && outputNames.length >= 3;
    let hInputName: string | undefined;
    let cInputName: string | undefined;
    let hOutputName: string | undefined;
    let cOutputName: string | undefined;

    if (isRecurrent) {
      const otherInputs = inputNames.filter((n) => n !== obsInputName);
      const hInExact = new Set(['h_in', 'h', 'hidden_in', 'h0']);
      const cInExact = new Set(['c_in', 'c', 'cell_in', 'c0']);
      hInputName = otherInputs.find((n) => hInExact.has(n));
      cInputName = otherInputs.find((n) => n !== hInputName && cInExact.has(n));

      const otherOutputs = outputNames.filter((n) => n !== actionOutputName);
      const hOutExact = new Set(['h_out', 'h', 'hidden_out', 'hn']);
      const cOutExact = new Set(['c_out', 'c', 'cell_out', 'cn']);
      hOutputName = otherOutputs.find((n) => hOutExact.has(n));
      cOutputName = otherOutputs.find((n) => n !== hOutputName && cOutExact.has(n));

      if (!hInputName || !cInputName || !hOutputName || !cOutputName) {
        releaseSession(session);
        throw new Error(
          `Incompatible recurrent ONNX policy "${cleanLabel}": expected LSTM state inputs ('h_in'/'c_in' or 'h'/'c') and outputs ('h_out'/'c_out' or 'h'/'c'), got inputs [${inputNames.join(', ')}] and outputs [${outputNames.join(', ')}].`
        );
      }
    }

    // Dry-run validation probe to verify observation (47-dim) and action (12-dim) dimensions
    try {
      const zeroObs = new Float32Array(POLICY_OBS_DIM);
      const feeds: Record<string, ort.Tensor> = {
        [obsInputName]: new ort.Tensor('float32', zeroObs, [1, POLICY_OBS_DIM]),
      };
      if (isRecurrent && hInputName && cInputName) {
        feeds[hInputName] = new ort.Tensor(
          'float32',
          new Float32Array(POLICY_LSTM_HIDDEN_DIM),
          [1, 1, POLICY_LSTM_HIDDEN_DIM]
        );
        feeds[cInputName] = new ort.Tensor(
          'float32',
          new Float32Array(POLICY_LSTM_HIDDEN_DIM),
          [1, 1, POLICY_LSTM_HIDDEN_DIM]
        );
      }

      const outputs = await session.run(feeds);
      const rawAction = outputs[actionOutputName]?.data;
      if (!(rawAction instanceof Float32Array) || rawAction.length !== POLICY_ACT_DIM) {
        const gotLen = rawAction ? rawAction.length : 0;
        releaseSession(session);
        throw new Error(
          `Incompatible ONNX policy "${cleanLabel}": expected ${POLICY_ACT_DIM}-dim action output [1, ${POLICY_ACT_DIM}] for Unitree G1 12-DoF, but got length ${gotLen} on output "${actionOutputName}".`
        );
      }

      for (let i = 0; i < rawAction.length; i++) {
        if (!Number.isFinite(rawAction[i])) {
          releaseSession(session);
          throw new Error(
            `Incompatible ONNX policy "${cleanLabel}": dry-run produced non-finite (NaN/Inf) action values.`
          );
        }
      }

      if (isRecurrent && hOutputName && cOutputName) {
        const hTensor = outputs[hOutputName];
        const cTensor = outputs[cOutputName];
        const rawH = hTensor?.data;
        const rawC = cTensor?.data;
        const hDims = hTensor?.dims;
        const cDims = cTensor?.dims;
        const validStateShape = (dims?: readonly number[]): boolean =>
          Boolean(
            dims &&
              dims.length === 3 &&
              dims[0] === 1 &&
              dims[1] === 1 &&
              dims[2] === POLICY_LSTM_HIDDEN_DIM
          );
        if (
          !(rawH instanceof Float32Array) ||
          rawH.length !== POLICY_LSTM_HIDDEN_DIM ||
          !(rawC instanceof Float32Array) ||
          rawC.length !== POLICY_LSTM_HIDDEN_DIM ||
          !validStateShape(hDims) ||
          !validStateShape(cDims)
        ) {
          releaseSession(session);
          throw new Error(
            `Incompatible recurrent ONNX policy "${cleanLabel}": expected 3D LSTM hidden/cell state shape [1, 1, ${POLICY_LSTM_HIDDEN_DIM}] on outputs "${hOutputName}", "${cOutputName}".`
          );
        }
      }
    } catch (err) {
      releaseSession(session);
      if (err instanceof Error && err.message.startsWith('Incompatible')) {
        throw err;
      }
      const detail = err instanceof Error ? err.message : String(err);
      throw new Error(
        `Incompatible ONNX policy "${cleanLabel}": PushBot requires a 47-dim proprioceptive observation input [1, 47] and 12-dim action output [1, 12] (model inputs: [${inputNames.join(', ')}], outputs: [${outputNames.join(', ')}]). Details: ${detail}`
      );
    }

    // Swap in validated session and release any previous custom session for this target
    releaseSession(this.customSlots[target]?.session);
    this.customSlots[target] = {
      session,
      label: cleanLabel,
      isRecurrent,
      inputNames,
      outputNames,
      obsInputName,
      hInputName,
      cInputName,
      actionOutputName,
      hOutputName,
      cOutputName,
    };

    return {
      label: cleanLabel,
      target,
      inputNames,
      outputNames,
      isRecurrent,
    };
  }

  resetCustomPolicy(target: PolicyTarget | 'both' = 'both'): void {
    const targets: PolicyTarget[] = target === 'both' ? ['primary', 'ghost'] : [target];
    for (const t of targets) {
      releaseSession(this.customSlots[t]?.session);
      delete this.customSlots[t];
    }
  }

  async inferForTarget(
    target: PolicyTarget,
    defaultPolicyId: PolicyId,
    obs: Float32Array,
    state: LstmState
  ): Promise<PolicyInferenceResult> {
    const custom = this.customSlots[target];
    if (!custom) {
      return this.infer(defaultPolicyId, obs, state);
    }

    if (obs.length !== POLICY_OBS_DIM) {
      throw new Error(`Expected observation length ${POLICY_OBS_DIM}, got ${obs.length}.`);
    }

    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const feeds: Record<string, ort.Tensor> = {
      [custom.obsInputName]: new ort.Tensor('float32', obs, [1, POLICY_OBS_DIM]),
    };

    if (custom.isRecurrent && custom.hInputName && custom.cInputName) {
      feeds[custom.hInputName] = new ort.Tensor('float32', state.h, [1, 1, POLICY_LSTM_HIDDEN_DIM]);
      feeds[custom.cInputName] = new ort.Tensor('float32', state.c, [1, 1, POLICY_LSTM_HIDDEN_DIM]);
    }

    const outputs = await custom.session.run(feeds);
    const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();

    const rawAction = outputs[custom.actionOutputName]?.data;
    if (!(rawAction instanceof Float32Array) || rawAction.length !== POLICY_ACT_DIM) {
      throw new Error(`Unexpected action output shape for custom policy "${custom.label}".`);
    }

    let nextState: LstmState = cloneLstmState(state);
    if (custom.isRecurrent && custom.hOutputName && custom.cOutputName) {
      const rawH = outputs[custom.hOutputName]?.data;
      const rawC = outputs[custom.cOutputName]?.data;
      if (rawH instanceof Float32Array && rawC instanceof Float32Array) {
        nextState = {
          h: new Float32Array(rawH),
          c: new Float32Array(rawC),
        };
      }
    }

    return {
      action: new Float32Array(rawAction),
      nextState,
      inferenceMs: t1 - t0,
    };
  }

  async infer(
    policyId: PolicyId,
    obs: Float32Array,
    state: LstmState
  ): Promise<PolicyInferenceResult> {
    const session = this.sessions[policyId];
    if (!session) {
      throw new Error(`ONNX session for policy "${policyId}" is not initialized.`);
    }
    if (obs.length !== POLICY_OBS_DIM) {
      throw new Error(`Expected observation length ${POLICY_OBS_DIM}, got ${obs.length}.`);
    }
    if (state.h.length !== POLICY_LSTM_HIDDEN_DIM || state.c.length !== POLICY_LSTM_HIDDEN_DIM) {
      throw new Error(`Expected LSTM hidden/cell length ${POLICY_LSTM_HIDDEN_DIM}.`);
    }

    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const obsTensor = new ort.Tensor('float32', obs, [1, POLICY_OBS_DIM]);
    const hTensor = new ort.Tensor('float32', state.h, [1, 1, POLICY_LSTM_HIDDEN_DIM]);
    const cTensor = new ort.Tensor('float32', state.c, [1, 1, POLICY_LSTM_HIDDEN_DIM]);

    const outputs = await session.run({
      obs: obsTensor,
      h_in: hTensor,
      c_in: cTensor,
    });
    const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();

    const rawAction = outputs.action?.data;
    const rawH = outputs.h_out?.data;
    const rawC = outputs.c_out?.data;

    if (
      !(rawAction instanceof Float32Array) ||
      rawAction.length !== POLICY_ACT_DIM ||
      !(rawH instanceof Float32Array) ||
      rawH.length !== POLICY_LSTM_HIDDEN_DIM ||
      !(rawC instanceof Float32Array) ||
      rawC.length !== POLICY_LSTM_HIDDEN_DIM
    ) {
      throw new Error(`Unexpected ONNX output shape for policy "${policyId}".`);
    }

    return {
      action: new Float32Array(rawAction),
      nextState: {
        h: new Float32Array(rawH),
        c: new Float32Array(rawC),
      },
      inferenceMs: t1 - t0,
    };
  }

  dispose(): void {
    const ids: PolicyId[] = ['g1_rl_locomotion'];
    for (const id of ids) {
      releaseSession(this.sessions[id]);
      delete this.sessions[id];
    }
    this.resetCustomPolicy('both');
    this.initialized = false;
  }
}
