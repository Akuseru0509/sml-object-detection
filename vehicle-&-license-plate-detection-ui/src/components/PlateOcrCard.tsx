import React, { useEffect, useState } from 'react';
import { BoundingBox } from '../types';
import { cropDetectionBox } from '../utils/canvasRenderer';
import { FileText } from 'lucide-react';

interface PlateOcrCardProps {
  currentImage: string | null;
  detections: BoundingBox[];
  ocrEngine?: string;
  onHoverDetection: (id: string | null) => void;
  hoveredDetectionId: string | null;
}

export const PlateOcrCard: React.FC<PlateOcrCardProps> = ({
  currentImage,
  detections,
  ocrEngine,
  onHoverDetection,
  hoveredDetectionId,
}) => {
  const [croppedMap, setCroppedMap] = useState<Record<string, string>>({});

  const plateDetections = detections.filter(
    (d) => d.class === 'license_plate' || d.class === 'license_plate_2line'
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
          Engine: {ocrEngine || 'Gemini'}
        </span>
      </div>

      <div className="space-y-3 font-mono">
        {plateDetections.map((plate) => {
          const isHovered = hoveredDetectionId === plate.id;
          const geminiCandidate = plate.debug?.ocrCandidates?.find(
            (candidate) => candidate.engine === 'gemini' && candidate.sentImageDataUrl
          );
          const cropUrl = geminiCandidate?.sentImageDataUrl || croppedMap[plate.id];
          const confPercent = plate.ocrConfidence
            ? `${(plate.ocrConfidence * 100).toFixed(1)}%`
            : 'N/A';

          return (
            <div
              key={plate.id}
              onMouseEnter={() => onHoverDetection(plate.id)}
              onMouseLeave={() => onHoverDetection(null)}
              className={`grid grid-cols-[120px_1fr_auto] gap-3 p-2.5 bg-slate-50 border-l-4 border-emerald-500 rounded-r-lg transition-all ${
                isHovered
                  ? 'bg-emerald-50/50 shadow-sm border-l-emerald-600'
                  : 'hover:bg-slate-100/70'
              }`}
            >
              <div className="flex flex-col gap-1 min-w-0">
                <div className="h-16 bg-slate-200 rounded flex items-center justify-center overflow-hidden border border-slate-300">
                  {cropUrl ? (
                    <img
                      src={cropUrl}
                      alt={plate.ocrText || 'Gemini crop'}
                      className="max-w-full max-h-full object-contain"
                    />
                  ) : (
                    <span className="text-[8px] font-bold text-slate-400">ROI</span>
                  )}
                </div>
                <div className="text-[8px] text-slate-500 uppercase tracking-wider truncate">
                  Gemini crop
                  {geminiCandidate?.sentImageSize
                    ? ` ${geminiCandidate.sentImageSize.width}x${geminiCandidate.sentImageSize.height}`
                    : ''}
                </div>
              </div>

              {/* Plate Text & Details */}
              <div className="flex-1 min-w-0">
                <div className="text-xs font-bold text-slate-800 tracking-wider">
                  {plate.ocrText || 'N/A'}
                </div>
                <div className="text-[9px] text-slate-500 uppercase tracking-wider">
                  Confidence: {confPercent} | {plate.plateType === '2-line' ? '2-Line' : '1-Line'}
                </div>
                {geminiCandidate?.text !== undefined && (
                  <div className="text-[9px] text-slate-500 uppercase tracking-wider truncate">
                    Gemini raw: {geminiCandidate.text || 'N/A'}
                  </div>
                )}
                {geminiCandidate?.rawResponse && geminiCandidate.rawResponse !== geminiCandidate.text && (
                  <div className="text-[9px] text-slate-500 uppercase tracking-wider truncate">
                    Response: {geminiCandidate.rawResponse}
                  </div>
                )}
                {geminiCandidate?.error && (
                  <div className="text-[9px] text-red-600 uppercase tracking-wider truncate">
                    Gemini error: {geminiCandidate.error}
                  </div>
                )}
              </div>

              <div className="w-1" />
            </div>
          );
        })}
      </div>
    </div>
  );
};
