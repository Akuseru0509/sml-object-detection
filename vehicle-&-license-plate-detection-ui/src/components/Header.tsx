import React from 'react';
import { DetectionMode } from '../types';

interface HeaderProps {
  mode: DetectionMode;
  onModeChange: (mode: DetectionMode) => void;
  isDetecting: boolean;
}

export const Header: React.FC<HeaderProps> = ({ mode, onModeChange, isDetecting }) => {
  return (
    <header className="h-16 bg-white border-b border-slate-200 flex items-center justify-between px-4 sm:px-8 shrink-0 z-30 sticky top-0">
      <div className="flex items-center gap-3">
        <div className="w-8 h-8 bg-indigo-600 rounded-lg flex items-center justify-center shadow-sm">
          <div className="w-3.5 h-3.5 border-2 border-white rounded-full"></div>
        </div>
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-base sm:text-lg font-bold tracking-tight text-slate-800">
              HOCTHONGKE
            </h1>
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
