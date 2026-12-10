import React, { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Cpu,
  RotateCcw,
  Upload,
  X,
} from 'lucide-react';

export interface CustomPolicySlotState {
  primaryLabel: string | null;
  ghostLabel: string | null;
}

interface ThesisContextModalProps {
  open: boolean;
  customPolicies: CustomPolicySlotState;
  onClose: () => void;
  onUploadCustomPolicy: (
    label: string,
    buffer: ArrayBuffer,
    target: 'primary' | 'ghost'
  ) => Promise<void>;
  onResetDefaultPolicies: () => void;
}

export const ThesisContextModal: React.FC<ThesisContextModalProps> = ({
  open,
  customPolicies,
  onClose,
  onUploadCustomPolicy,
  onResetDefaultPolicies,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [uploadTarget, setUploadTarget] = useState<'primary' | 'ghost'>('primary');
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploadSuccess, setUploadSuccess] = useState<string | null>(null);
  const [dragOver, setDragOver] = useState(false);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  const MAX_ONNX_BYTES = 50 * 1024 * 1024;

  const processFile = async (file: File) => {
    setUploadError(null);
    setUploadSuccess(null);

    if (!file.name.toLowerCase().endsWith('.onnx')) {
      setUploadError(
        'Please select a valid .onnx checkpoint file (47-dim observation, 12-dim leg action).'
      );
      return;
    }

    if (file.size > MAX_ONNX_BYTES) {
      setUploadError(
        `File is too large (${(file.size / (1024 * 1024)).toFixed(1)} MB). Maximum supported size is 50 MB.`
      );
      return;
    }

    setUploading(true);
    try {
      const buffer = await file.arrayBuffer();
      const cleanLabel = file.name.replace(/\.onnx$/i, '');
      await onUploadCustomPolicy(cleanLabel, buffer, uploadTarget);
      setUploadSuccess(
        `Loaded "${cleanLabel}" onto ${uploadTarget === 'primary' ? 'Primary Robot' : 'Ghost Twin'}.`
      );
    } catch (err) {
      const msg =
        err instanceof Error
          ? err.message
          : 'Failed to load ONNX policy. Check observation (47-dim) and action (12-dim) shapes.';
      setUploadError(msg);
    } finally {
      setUploading(false);
      if (fileInputRef.current) {
        fileInputRef.current.value = '';
      }
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      void processFile(file);
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      void processFile(file);
    }
  };

  const hasCustom = Boolean(customPolicies.primaryLabel || customPolicies.ghostLabel);

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="thesis-modal-title"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="thesis-modal">
        <div className="basin-header">
          <div>
            <div className="thesis-eyebrow">
              <Cpu size={12} />
              <span>Browser Physics &amp; RL Policy Lab</span>
            </div>
            <h2 id="thesis-modal-title" className="basin-title">
              Method &amp; load custom .onnx policy
            </h2>
            <p className="basin-subtitle">
              Client-side Unitree G1 rigid-body simulation and neural locomotion inference
              for interactive push recovery and deployment perturbation inspection.
            </p>
          </div>
          <button
            type="button"
            className="icon-close-btn"
            onClick={onClose}
            aria-label="Close method and policy loader"
          >
            <X size={16} />
          </button>
        </div>

        <div className="thesis-grid">
          {/* Left column: Architecture & Physics Stack + Counterfactual Ghost Twin */}
          <div className="thesis-col">
            <section className="thesis-card">
              <div className="thesis-card-header-row">
                <span className="thesis-card-title">1. Architecture &amp; physics stack</span>
                <span className="thesis-chip tabular">500 Hz Sim &middot; 50 Hz Policy</span>
              </div>
              <p className="thesis-copy">
                Everything runs locally in your browser tab with no backend server, combining
                compiled MuJoCo dynamics with ONNX Runtime Web (WASM, CPU):
              </p>

              <table className="thesis-table">
                <thead>
                  <tr>
                    <th>Layer</th>
                    <th>Implementation</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td>
                      <strong>Robot Model</strong>
                    </td>
                    <td>
                      <code>unitree_rl_gym</code> Unitree G1 12-DOF MJCF with 27 CAD STL meshes.
                    </td>
                  </tr>
                  <tr>
                    <td>
                      <strong>Physics Engine</strong>
                    </td>
                    <td>
                      500 Hz MuJoCo 3.3.8 WASM rigid-body contact solver (2 ms timestep, PD leg
                      actuators).
                    </td>
                  </tr>
                  <tr>
                    <td>
                      <strong>RL Policy</strong>
                    </td>
                    <td>
                      50 Hz ONNX Runtime Web (WASM, CPU) LSTM-64 locomotion policy over 47-dim
                      proprioceptive observations.
                    </td>
                  </tr>
                  <tr>
                    <td>
                      <strong>Stability &amp; Forces</strong>
                    </td>
                    <td>
                      LIPM Capture Point margin and MuJoCo <code>efc_force</code> 3D
                      Ground-Reaction Forces (GRFs).
                    </td>
                  </tr>
                </tbody>
              </table>
            </section>

            <section className="thesis-card">
              <div className="thesis-card-title">2. Counterfactual ghost twin</div>
              <p className="thesis-copy">
                When enabled, two independent MuJoCo WASM worlds step in lockstep from the
                same pre-shove state (identical <code>qpos</code>, <code>qvel</code>, LSTM
                memory, and external impulse). The orange ghost differs from the primary in one
                setting (+36 ms action delay, 0.30x floor friction, 0.60x torque, or sensor
                noise) so a single parameter change isolates deployment failure modes in real
                time:
              </p>
              <p className="thesis-copy">
                Compare control latency delays, low-friction floors, weakened actuators, or a
                second custom <code>.onnx</code> checkpoint side-by-side against the primary
                robot under the same disturbance.
              </p>
            </section>
          </div>

          {/* Right column: Drop-In Custom G1 .onnx Policy Loader */}
          <div className="thesis-col">
            <section className="thesis-card">
              <div className="thesis-card-header-row">
                <span className="thesis-card-title">3. Drop-in custom G1 .onnx policy loader</span>
                {hasCustom ? (
                  <button
                    type="button"
                    className="thesis-inline-reset"
                    onClick={() => {
                      setUploadError(null);
                      setUploadSuccess(null);
                      onResetDefaultPolicies();
                    }}
                  >
                    <RotateCcw size={11} />
                    Reset Default
                  </button>
                ) : (
                  <span className="thesis-chip tabular">47-obs &middot; 12-act</span>
                )}
              </div>

              <p className="thesis-copy">
                Test your own Unitree G1 locomotion checkpoint live in the browser. Drop any{' '}
                <code>.onnx</code> actor matching the standard <code>unitree_rl_gym</code>{' '}
                47-dim observation and 12-dim leg action interface onto the Primary Robot or
                compare it head-to-head in the Ghost Twin.
              </p>

              <div className="thesis-target-row">
                <span className="slider-label">Load target</span>
                <div className="target-switch" role="group" aria-label="Custom ONNX target">
                  <button
                    type="button"
                    className={`target-btn ${uploadTarget === 'primary' ? 'active' : ''}`}
                    onClick={() => setUploadTarget('primary')}
                  >
                    Primary Robot
                  </button>
                  <button
                    type="button"
                    className={`target-btn ${uploadTarget === 'ghost' ? 'active' : ''}`}
                    onClick={() => setUploadTarget('ghost')}
                  >
                    Ghost Twin
                  </button>
                </div>
              </div>

              <div
                className={`onnx-dropzone ${dragOver ? 'drag-over' : ''}`}
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragOver(true);
                }}
                onDragLeave={() => setDragOver(false)}
                onDrop={handleDrop}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".onnx"
                  className="onnx-file-input"
                  onChange={handleFileChange}
                />
                <button
                  type="button"
                  className="btn btn-secondary-accent"
                  disabled={uploading}
                  onClick={() => fileInputRef.current?.click()}
                >
                  <Upload size={13} />
                  {uploading ? 'Validating & Loading .onnx...' : 'Load Custom G1 .onnx'}
                </button>
                <span className="onnx-hint">
                  Or drag &amp; drop a <code>.onnx</code> file here (47-dim obs, 12-dim leg actions)
                </span>
              </div>

              {hasCustom && (
                <div className="onnx-active-slots">
                  {customPolicies.primaryLabel && (
                    <span className="onnx-slot-pill">
                      Primary: <strong>{customPolicies.primaryLabel}</strong>
                    </span>
                  )}
                  {customPolicies.ghostLabel && (
                    <span className="onnx-slot-pill ghost">
                      Ghost: <strong>{customPolicies.ghostLabel}</strong>
                    </span>
                  )}
                </div>
              )}

              {uploadSuccess && (
                <div className="onnx-feedback success">
                  <CheckCircle2 size={13} />
                  <span>{uploadSuccess}</span>
                </div>
              )}

              {uploadError && (
                <div className="onnx-feedback error">
                  <AlertCircle size={13} />
                  <span>{uploadError}</span>
                </div>
              )}

              <p className="thesis-footnote">
                <strong>Policy I/O contract:</strong> Input <code>[1, 47]</code> (base ang vel,
                projected gravity, velocity cmd, 12 joint pos/vel, 12 prev actions, 2 gait phase
                signals) and optional recurrent hidden states; output <code>[1, 12]</code> actions
                (targets = 0.25 x action + default pose) at 50 Hz. Models stay local in browser
                memory (50 MB max).
              </p>
            </section>
          </div>
        </div>

        <p className="thesis-footnote">
          <em>
            Built as an interactive disturbance visualization tool alongside ongoing
            humanoid RL research at ETH Zurich.
          </em>{' '}
          Unitree G1 model, meshes, and pretrained locomotion policy from{' '}
          <code>unitree_rl_gym</code> under the Unitree BSD-3-Clause license.
        </p>
      </div>
    </div>
  );
};
