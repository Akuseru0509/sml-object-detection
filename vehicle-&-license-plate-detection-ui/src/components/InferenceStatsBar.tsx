import React from 'react';
import { DetectionResult } from '../types';
import { Zap, Activity, Gauge, Clock, MonitorCheck, Cpu } from 'lucide-react';

interface InferenceStatsBarProps {
  detectionResult: DetectionResult | null;
}

export const InferenceStatsBar: React.FC<InferenceStatsBarProps> = ({ detectionResult }) => {
  const inferenceTime = detectionResult?.inferenceTimeMs ?? 18.42;
  const totalVehicles = detectionResult ? detectionResult.totalVehicles + detectionResult.totalPlates : 0;
  const fps = detectionResult?.fps ?? 0;
  const resolution = detectionResult?.resolution ?? 'No image';
  const modelName = detectionResult?.modelName ?? 'DETR CPU / Local API';

  return (
    <footer className="h-14 bg-white border-t border-slate-200 flex items-center justify-between px-4 sm:px-8 shrink-0 z-10 text-slate-900">
      <div className="flex items-center gap-4 sm:gap-6">
        <div className="flex items-center gap-2">
          <div className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse"></div>
          <span className="text-[10px] font-bold text-slate-500 uppercase tracking-widest hidden sm:inline">
            Model Engine:
          </span>
          <span className="text-xs font-mono font-bold text-slate-800 bg-slate-100 px-2 py-0.5 rounded border border-slate-200">
            {modelName}
          </span>
        </div>

        <div className="hidden md:flex items-center gap-2 text-slate-500 text-xs">
          <span className="text-[9px] font-bold text-slate-400 uppercase tracking-widest">Res:</span>
          <span className="font-mono font-semibold text-slate-700">{resolution}</span>
        </div>
      </div>

      <div className="flex gap-6 sm:gap-10 items-center">
        <div className="text-right">
          <div className="text-[9px] font-bold text-slate-400 uppercase tracking-widest">Throughput</div>
          <div className="text-xs sm:text-sm font-mono font-bold text-slate-700">~{fps} FPS</div>
        </div>
        <div className="text-right">
          <div className="text-[9px] font-bold text-slate-400 uppercase tracking-widest">Total Objects</div>
          <div className="text-xs sm:text-sm font-mono font-bold text-slate-800">
            {String(totalVehicles).padStart(2, '0')}
          </div>
        </div>
        <div className="text-right">
          <div className="text-[9px] font-bold text-slate-400 uppercase tracking-widest">Inference Time</div>
          <div className="text-xs sm:text-sm font-mono font-bold text-indigo-600">{inferenceTime.toFixed(2)} ms</div>
        </div>
      </div>
    </footer>
  );
};
