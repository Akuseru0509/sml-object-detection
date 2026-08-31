import React from 'react';
import { BoundingBox, DetectionResult } from '../types';
import { CLASS_CONFIG } from '../data/sampleData';
import { Search, ExternalLink, Hash, CheckCircle, Database } from 'lucide-react';

interface DetectionResultsTableProps {
  detectionResult: DetectionResult | null;
  hoveredDetectionId: string | null;
  selectedDetectionId: string | null;
  onHoverDetection: (id: string | null) => void;
  onSelectDetection: (id: string | null) => void;
  onLookupPlate: (plateText: string) => void;
}

export const DetectionResultsTable: React.FC<DetectionResultsTableProps> = ({
  detectionResult,
  hoveredDetectionId,
  selectedDetectionId,
  onHoverDetection,
  onSelectDetection,
  onLookupPlate,
}) => {
  if (!detectionResult || detectionResult.detections.length === 0) {
    return (
      <div className="bg-white rounded-xl border border-slate-200 p-6 text-center text-slate-400 shadow-sm">
        <Database className="w-8 h-8 mx-auto text-slate-300 mb-2" />
        <p className="text-sm font-bold text-slate-700 uppercase tracking-wider">No detection results yet</p>
        <p className="text-xs text-slate-400 mt-1">Upload an image and press "Detect" to run the model.</p>
      </div>
    );
  }

  // Sort detections: Plates first, then high confidence
  const sortedDetections = [...detectionResult.detections].sort((a, b) => {
    const isPlateA = a.class.includes('plate') ? 1 : 0;
    const isPlateB = b.class.includes('plate') ? 1 : 0;
    if (isPlateA !== isPlateB) return isPlateB - isPlateA;
    return b.confidence - a.confidence;
  });

  return (
    <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden flex flex-col">
      <div className="p-4 border-b border-slate-200 bg-white flex items-center justify-between">
        <h2 className="text-[10px] font-black text-slate-400 uppercase tracking-widest flex items-center gap-1.5">
          <Hash className="w-3.5 h-3.5 text-indigo-600" />
          Detection Results ({sortedDetections.length})
        </h2>
        <span className="text-[11px] text-slate-500 font-mono">
          Inference: <span className="text-indigo-600 font-bold">{detectionResult.inferenceTimeMs} ms</span>
        </span>
      </div>

      <div className="overflow-x-auto max-h-[360px] scrollbar-thin">
        <table className="w-full text-left text-xs text-slate-700 border-collapse">
          <thead className="bg-slate-50 text-slate-500 uppercase text-[10px] font-bold tracking-wider sticky top-0 z-10 border-b border-slate-200">
            <tr>
              <th className="px-3 py-2.5">Class / Type</th>
              <th className="px-3 py-2.5">BBox Conf</th>
              <th className="px-3 py-2.5">Plate OCR</th>
              <th className="px-3 py-2.5">OCR Conf</th>
              <th className="px-3 py-2.5 text-right">Action</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {sortedDetections.map((det) => {
              const classConf = CLASS_CONFIG[det.class] || {
                label: det.class,
                badgeBg: 'bg-slate-100 text-slate-700 border-slate-200',
              };
              const isHovered = hoveredDetectionId === det.id;
              const isSelected = selectedDetectionId === det.id;
              const hasOcr = Boolean(det.ocrText);

              return (
                <tr
                  key={det.id}
                  onMouseEnter={() => onHoverDetection(det.id)}
                  onMouseLeave={() => onHoverDetection(null)}
                  onClick={() => onSelectDetection(isSelected ? null : det.id)}
                  className={`transition-colors cursor-pointer ${
                    isSelected
                      ? 'bg-indigo-50 text-slate-900'
                      : isHovered
                      ? 'bg-slate-50 text-slate-900'
                      : 'hover:bg-slate-50/70'
                  }`}
                >
                  {/* Class Badge */}
                  <td className="px-3 py-2.5 whitespace-nowrap">
                    <span
                      className={`inline-flex items-center px-2 py-0.5 rounded text-[10px] font-bold border uppercase tracking-wider ${classConf.badgeBg}`}
                    >
                      {classConf.label}
                    </span>
                  </td>

                  {/* BBox Confidence */}
                  <td className="px-3 py-2.5 font-mono font-bold text-slate-800">
                    <span
                      className={
                        det.confidence >= 0.9
                          ? 'text-emerald-600'
                          : det.confidence >= 0.8
                          ? 'text-indigo-600'
                          : 'text-amber-600'
                      }
                    >
                      {det.confidence.toFixed(2)}
                    </span>
                  </td>

                  {/* Plate OCR Text */}
                  <td className="px-3 py-2.5 whitespace-nowrap">
                    {hasOcr ? (
                      <span className="font-mono font-bold bg-slate-100 px-2 py-0.5 rounded border border-slate-200 text-slate-900 tracking-wider">
                        {det.ocrText}
                      </span>
                    ) : (
                      <span className="text-slate-300 text-[11px]">N/A</span>
                    )}
                  </td>

                  {/* OCR Confidence */}
                  <td className="px-3 py-2.5 font-mono">
                    {det.ocrConfidence ? (
                      <span className="text-emerald-600 font-bold">{(det.ocrConfidence * 100).toFixed(0)}%</span>
                    ) : (
                      <span className="text-slate-300">N/A</span>
                    )}
                  </td>

                  {/* Action */}
                  <td className="px-3 py-2.5 text-right whitespace-nowrap">
                    {hasOcr ? (
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          if (det.ocrText) onLookupPlate(det.ocrText);
                        }}
                        className="px-2.5 py-1 rounded bg-indigo-50 hover:bg-indigo-100 text-indigo-700 border border-indigo-200 text-[10px] font-bold uppercase tracking-wider inline-flex items-center gap-1 transition-colors"
                      >
                        <Search className="w-3 h-3" />
                        <span>Lookup</span>
                      </button>
                    ) : (
                      <span className="text-slate-300 text-[10px]">N/A</span>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
};
