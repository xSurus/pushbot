import React from 'react';
import { BookOpen } from 'lucide-react';
import type { SimSnapshot } from '../types/sim';

interface HeaderHudProps {
  snapshot: SimSnapshot | null;
  onOpenThesisContext: () => void;
}

export const HeaderHud: React.FC<HeaderHudProps> = ({
  snapshot,
  onOpenThesisContext,
}) => {
  const fps = snapshot ? Math.round(snapshot.fps) : 60;
  const fallen = snapshot?.hasFallen ?? false;
  const inferenceMs = snapshot ? snapshot.inferenceMs.toFixed(1) : '0.0';
  const physicsHz = snapshot?.physicsHz ?? 500;
  const realTimeFactor = snapshot?.realTimeFactor ?? 1;

  return (
    <header className="header-hud">
      <div className="header-title-row">
        <h1 className="brand-title">PushBot</h1>
        <button
          type="button"
          className="thesis-trigger-btn"
          onClick={onOpenThesisContext}
        >
          <BookOpen size={12} />
          <span>Method &amp; Load .onnx</span>
        </button>
      </div>
      <p className="brand-subtitle">
        Unitree G1 &middot;{' '}
        {snapshot?.isCustomPrimaryPolicy
          ? `Custom ONNX (${snapshot.primaryPolicyLabel})`
          : 'RL Locomotion Policy (unitree_rl_gym)'}
      </p>
      <div className="status-line tabular">
        <span className={`status-dot ${fallen ? 'fallen' : ''}`} />
        <span>{fallen ? 'Fallen' : 'Upright'}</span>
        <span className="status-sep">&middot;</span>
        <span>{fps} fps</span>
        <span className="status-sep">&middot;</span>
        <span>WASM {inferenceMs} ms</span>
        <span className="status-sep">&middot;</span>
        <span>
          {physicsHz} Hz MuJoCo
          {realTimeFactor < 0.98 ? ` (${realTimeFactor.toFixed(2)}x RT)` : ''}
        </span>
      </div>
    </header>
  );
};
