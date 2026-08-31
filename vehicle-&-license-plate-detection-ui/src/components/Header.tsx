import React from 'react';
import { DetectionMode, DetectionModel } from '../types';
import { Cpu, ShieldCheck, Layers, Sparkles } from 'lucide-react';

interface HeaderProps {
  mode: DetectionMode;
  model: DetectionModel;
  onModeChange: (mode: DetectionMode) => void;
  onModelChange: (model: DetectionModel) => void;
  isDetecting: boolean;
}

export const Header: React.FC<HeaderProps> = ({ mode, model, onModeChange, onModelChange, isDetecting }) => {
  return (
    <header className="h-16 bg-white border-b border-slate-200 flex items-center justify-between px-4 sm:px-8 shrink-0 z-30 sticky top-0">
      <div className="flex items-center gap-3">
        <div className="w-8 h-8 bg-indigo-600 rounded-lg flex items-center justify-center shadow-sm">
          <div className="w-3.5 h-3.5 border-2 border-white rounded-full"></div>
        </div>
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-base sm:text-lg font-bold tracking-tight text-slate-800">
              VISION<span className="text-indigo-600 underline decoration-2 underline-offset-4">DETECT</span> PRO
            </h1>
            <span className="hidden sm:inline-flex px-2 py-0.5 rounded bg-slate-100 text-[10px] font-bold text-slate-500 uppercase tracking-widest border border-slate-200">
              Internal v2.4.0
            </span>
          </div>
        </div>
      </div>

      <div className="flex items-center gap-3 sm:gap-6">
        <div className="flex items-center gap-2">
          <div className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse"></div>
          <span className="text-xs font-semibold text-slate-500 hidden sm:inline uppercase tracking-wider">
            SYSTEM READY
          </span>
        </div>

        <div className="h-5 w-px bg-slate-200 hidden sm:block"></div>

        <div className="flex items-center gap-2 p-1 bg-slate-50 border border-slate-200 rounded-lg">
          <button
            id="btn-model-yolo"
            type="button"
            onClick={() => onModelChange('yolo')}
            disabled={isDetecting}
            className={`px-3 py-1.5 rounded-md text-[11px] font-bold uppercase tracking-wider transition-all ${
              model === 'yolo'
                ? 'bg-slate-900 text-white shadow-sm'
                : 'bg-transparent text-slate-600 hover:bg-slate-200/60'
            }`}
          >
            YOLO
          </button>
          <button
            id="btn-model-detr"
            type="button"
            onClick={() => onModelChange('detr')}
            disabled={isDetecting}
            className={`px-3 py-1.5 rounded-md text-[11px] font-bold uppercase tracking-wider transition-all ${
              model === 'detr'
                ? 'bg-indigo-600 text-white shadow-sm'
                : 'bg-transparent text-slate-600 hover:bg-slate-200/60'
            }`}
          >
            DETR
          </button>
        </div>

        <div className="h-5 w-px bg-slate-200 hidden sm:block"></div>

        {/* Mode Selector */}
        <div className="flex items-center gap-1.5 p-1 bg-slate-50 border border-slate-200 rounded-lg">
          <button
            id="btn-mode-vehicle-plate"
            type="button"
            onClick={() => onModeChange('vehicle_and_plate')}
            disabled={isDetecting}
            className={`px-3 py-1.5 rounded-md text-xs font-bold transition-all uppercase tracking-wider ${
              mode === 'vehicle_and_plate'
                ? 'bg-indigo-600 text-white shadow-sm'
                : 'bg-transparent text-slate-600 hover:bg-slate-200/60'
            }`}
          >
            Vehicle + Plate
          </button>
          <button
            id="btn-mode-plate-only"
            type="button"
            onClick={() => onModeChange('plate_only')}
            disabled={isDetecting}
            className={`px-3 py-1.5 rounded-md text-xs font-bold transition-all uppercase tracking-wider ${
              mode === 'plate_only'
                ? 'bg-indigo-600 text-white shadow-sm'
                : 'bg-transparent text-slate-600 hover:bg-slate-200/60'
            }`}
          >
            Plate Only
          </button>
        </div>
      </div>
    </header>
  );
};
