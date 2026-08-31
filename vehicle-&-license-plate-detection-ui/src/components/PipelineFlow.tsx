import React from 'react';
import { DetectionMode } from '../types';
import { ArrowRight, Image as ImageIcon, Scan, Car, Crop, FileText, Database } from 'lucide-react';

interface PipelineFlowProps {
  mode: DetectionMode;
  isDetecting: boolean;
}

export const PipelineFlow: React.FC<PipelineFlowProps> = ({ mode, isDetecting }) => {
  const isPlateOnly = mode === 'plate_only';

  return (
    <div className="bg-white border-b border-slate-200 px-4 sm:px-8 py-2.5">
      <div className="max-w-7xl mx-auto flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex items-center gap-2 text-slate-500 font-semibold uppercase tracking-wider text-[11px]">
          <span className="inline-block w-2 h-2 rounded-full bg-indigo-600 animate-pulse" />
          <span>Active Pipeline ({isPlateOnly ? 'Mode 1: Plate Only' : 'Mode 2: Vehicle + Plate'}):</span>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 sm:gap-2 text-slate-600">
          {/* Step 1: Input */}
          <div className="flex items-center gap-1.5 bg-slate-50 px-2.5 py-1 rounded-md border border-slate-200 font-medium text-[11px] uppercase tracking-wide">
            <ImageIcon className="w-3.5 h-3.5 text-indigo-500" />
            <span>1. Input Image</span>
          </div>

          <ArrowRight className="w-3 h-3 text-slate-300" />

          {/* Step 2: Detection */}
          {isPlateOnly ? (
            <div
              className={`flex items-center gap-1.5 px-2.5 py-1 rounded-md border font-medium text-[11px] uppercase tracking-wide ${
                isDetecting
                  ? 'bg-indigo-50 border-indigo-400 text-indigo-700 animate-pulse font-bold'
                  : 'bg-slate-50 border-slate-200 text-slate-700'
              }`}
            >
              <Scan className="w-3.5 h-3.5 text-emerald-500" />
              <span>2. Detect Plate</span>
            </div>
          ) : (
            <div
              className={`flex items-center gap-1.5 px-2.5 py-1 rounded-md border font-medium text-[11px] uppercase tracking-wide ${
                isDetecting
                  ? 'bg-indigo-50 border-indigo-400 text-indigo-700 animate-pulse font-bold'
                  : 'bg-slate-50 border-slate-200 text-slate-700'
              }`}
            >
              <Car className="w-3.5 h-3.5 text-indigo-500" />
              <span>2. Detect 5 Classes + Plate</span>
            </div>
          )}

          <ArrowRight className="w-3 h-3 text-slate-300" />

          {/* Step 3: Crop */}
          <div className="flex items-center gap-1.5 bg-slate-50 px-2.5 py-1 rounded-md border border-slate-200 font-medium text-[11px] uppercase tracking-wide">
            <Crop className="w-3.5 h-3.5 text-amber-500" />
            <span>3. Crop ROI</span>
          </div>

          <ArrowRight className="w-3 h-3 text-slate-300" />

          {/* Step 4: OCR */}
          <div className="flex items-center gap-1.5 bg-slate-50 px-2.5 py-1 rounded-md border border-slate-200 font-medium text-[11px] uppercase tracking-wide">
            <FileText className="w-3.5 h-3.5 text-emerald-500" />
            <span>4. OCR Engine</span>
          </div>

          <ArrowRight className="w-3 h-3 text-slate-300" />

          {/* Step 5: Lookup Demo DB */}
          <div className="flex items-center gap-1.5 bg-slate-50 px-2.5 py-1 rounded-md border border-slate-200 font-medium text-[11px] uppercase tracking-wide text-indigo-600">
            <Database className="w-3.5 h-3.5 text-indigo-500" />
            <span>5. DB Lookup</span>
          </div>
        </div>
      </div>
    </div>
  );
};
