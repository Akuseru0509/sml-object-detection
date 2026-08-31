import React, { useEffect, useState } from 'react';
import { BoundingBox } from '../types';
import { cropDetectionBox } from '../utils/canvasRenderer';
import { FileText, Search, CheckCircle2, ShieldAlert, Cpu } from 'lucide-react';

interface PlateOcrCardProps {
  currentImage: string | null;
  detections: BoundingBox[];
  onLookupPlate: (plateText: string) => void;
  onHoverDetection: (id: string | null) => void;
  hoveredDetectionId: string | null;
}

export const PlateOcrCard: React.FC<PlateOcrCardProps> = ({
  currentImage,
  detections,
  onLookupPlate,
  onHoverDetection,
  hoveredDetectionId,
}) => {
  const [croppedMap, setCroppedMap] = useState<Record<string, string>>({});

  const plateDetections = detections.filter(
    (d) => (d.class === 'license_plate' || d.class === 'license_plate_2line') && d.ocrText
  );

  // Generate real canvas image crops whenever image or plateDetections change
  useEffect(() => {
    if (!currentImage || plateDetections.length === 0) {
      setCroppedMap({});
      return;
    }

    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      const newMap: Record<string, string> = {};
      plateDetections.forEach((det) => {
        const crop = cropDetectionBox(img, det, 0.08);
        if (crop) newMap[det.id] = crop;
      });
      setCroppedMap(newMap);
    };
    img.src = currentImage;
  }, [currentImage, detections]);

  if (plateDetections.length === 0) return null;

  return (
    <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm flex flex-col overflow-hidden">
      <div className="flex items-center justify-between mb-4">
        <h2 className="text-[10px] font-black text-slate-400 uppercase tracking-widest flex items-center gap-1.5">
          <FileText className="w-3.5 h-3.5 text-emerald-600" />
          OCR Stream Results ({plateDetections.length})
        </h2>
        <span className="text-[10px] text-slate-500 font-mono font-bold uppercase tracking-wider bg-slate-100 px-2 py-0.5 rounded border border-slate-200">
          Engine: Tesseract OCR
        </span>
      </div>

      <div className="space-y-3 font-mono">
        {plateDetections.map((plate) => {
          const isHovered = hoveredDetectionId === plate.id;
          const cropUrl = croppedMap[plate.id];
          const confPercent = ((plate.ocrConfidence || 0.92) * 100).toFixed(1);

          return (
            <div
              key={plate.id}
              onMouseEnter={() => onHoverDetection(plate.id)}
              onMouseLeave={() => onHoverDetection(null)}
              className={`flex items-center gap-3 p-2.5 bg-slate-50 border-l-4 border-emerald-500 rounded-r-lg transition-all ${
                isHovered
                  ? 'bg-emerald-50/50 shadow-sm border-l-emerald-600'
                  : 'hover:bg-slate-100/70'
              }`}
            >
              {/* Cropped Image ROI */}
              <div className="w-14 h-9 bg-slate-200 rounded flex items-center justify-center overflow-hidden border border-slate-300 flex-shrink-0">
                {cropUrl ? (
                  <img
                    src={cropUrl}
                    alt={plate.ocrText}
                    className="max-w-full max-h-full object-contain filter contrast-125"
                  />
                ) : (
                  <span className="text-[8px] font-bold text-slate-400">ROI</span>
                )}
              </div>

              {/* Plate Text & Details */}
              <div className="flex-1 min-w-0">
                <div className="text-xs font-bold text-slate-800 tracking-wider">
                  {plate.ocrText}
                </div>
                <div className="text-[9px] text-slate-500 uppercase tracking-wider">
                  Confidence: {confPercent}% • {plate.plateType === '2-line' ? '2-Line' : '1-Line'}
                </div>
              </div>

              {/* Match / Lookup Action Badge */}
              <button
                type="button"
                onClick={() => plate.ocrText && onLookupPlate(plate.ocrText)}
                className="text-[10px] font-bold text-emerald-700 bg-emerald-100/80 hover:bg-emerald-200 px-2 py-1 rounded border border-emerald-300 uppercase tracking-wider flex items-center gap-1 transition-colors flex-shrink-0"
              >
                <Search className="w-3 h-3" />
                <span>Lookup</span>
              </button>
            </div>
          );
        })}
      </div>
    </div>
  );
};
