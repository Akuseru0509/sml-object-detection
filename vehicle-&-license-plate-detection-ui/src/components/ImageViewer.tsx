import React, { useRef, useEffect, useState } from 'react';
import { BoundingBox, DetectionResult, SamplePreset } from '../types';
import { renderDetectionCanvas, RenderOptions, exportAnnotatedImage } from '../utils/canvasRenderer';
import {
  Upload,
  Play,
  Download,
  RotateCcw,
  Sliders,
  Eye,
  Tag,
  Percent,
  FileSearch,
  Sparkles,
  Maximize2,
} from 'lucide-react';

interface ImageViewerProps {
  currentImage: string | null;
  presets: SamplePreset[];
  activePresetId: string | null;
  detectionResult: DetectionResult | null;
  isDetecting: boolean;
  errorMessage: string | null;
  confidenceThreshold: number;
  onConfidenceThresholdChange: (value: number) => void;
  hoveredDetectionId: string | null;
  selectedDetectionId: string | null;
  onSelectPreset: (preset: SamplePreset) => void;
  onUploadImage: (file: File) => void;
  onRunDetection: () => void;
  onSelectDetection: (id: string | null) => void;
  onHoverDetection: (id: string | null) => void;
}

export const ImageViewer: React.FC<ImageViewerProps> = ({
  currentImage,
  presets,
  activePresetId,
  detectionResult,
  isDetecting,
  errorMessage,
  confidenceThreshold,
  onConfidenceThresholdChange,
  hoveredDetectionId,
  selectedDetectionId,
  onSelectPreset,
  onUploadImage,
  onRunDetection,
  onSelectDetection,
  onHoverDetection,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const imageObjRef = useRef<HTMLImageElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Display Settings
  const [showBBoxes, setShowBBoxes] = useState(true);
  const [showLabels, setShowLabels] = useState(true);
  const [showConfidence, setShowConfidence] = useState(true);
  const [showOcr, setShowOcr] = useState(true);
  const [showSettingsDrawer, setShowSettingsDrawer] = useState(false);

  // Redraw canvas whenever state or detectionResult updates
  useEffect(() => {
    if (!currentImage || !canvasRef.current) return;

    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      imageObjRef.current = img;
      if (canvasRef.current) {
        const options: RenderOptions = {
          showBBoxes,
          showLabels,
          showConfidence,
          showOcr,
          hoveredId: hoveredDetectionId,
          selectedId: selectedDetectionId,
          minConfidence: confidenceThreshold,
          classFilters: {},
        };
        renderDetectionCanvas(
          canvasRef.current,
          img,
          detectionResult ? detectionResult.detections : [],
          options
        );
      }
    };
    img.src = currentImage;
  }, [
    currentImage,
    detectionResult,
    showBBoxes,
    showLabels,
    showConfidence,
    showOcr,
    confidenceThreshold,
    hoveredDetectionId,
    selectedDetectionId,
  ]);

  const handleDownload = () => {
    if (!canvasRef.current) return;
    exportAnnotatedImage(
      canvasRef.current,
      detectionResult?.inferenceTimeMs || 18.2,
      detectionResult?.modelName || 'YOLO CPU'
    );
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      onUploadImage(file);
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    const file = e.dataTransfer.files?.[0];
    if (file && (file.type === 'image/jpeg' || file.type === 'image/png' || file.type === 'image/webp')) {
      onUploadImage(file);
    }
  };

  return (
    <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden flex flex-col">
      {/* Top Bar: Sample Presets & Quick Overlays */}
      <div className="p-3.5 border-b border-slate-200 bg-white flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2 overflow-x-auto pb-1 sm:pb-0 scrollbar-thin">
          {presets.length > 0 ? (
            <>
              <span className="text-[10px] font-black text-slate-400 uppercase tracking-widest whitespace-nowrap flex items-center gap-1">
                <Sparkles className="w-3.5 h-3.5 text-indigo-600" /> Presets:
              </span>
              {presets.map((p) => {
                const isActive = activePresetId === p.id;
                return (
                  <button
                    key={p.id}
                    id={`btn-preset-${p.id}`}
                    type="button"
                    onClick={() => onSelectPreset(p)}
                    className={`px-3 py-1.5 rounded text-xs font-bold transition-all whitespace-nowrap uppercase tracking-wider ${
                      isActive
                        ? 'bg-indigo-600 text-white shadow-sm'
                        : 'bg-white text-slate-600 border border-slate-200 hover:bg-slate-50'
                    }`}
                  >
                    {p.title.split(' (')[0]}
                  </button>
                );
              })}
            </>
          ) : (
            <span className="text-[10px] font-black text-slate-400 uppercase tracking-widest whitespace-nowrap flex items-center gap-1">
              <Upload className="w-3.5 h-3.5 text-indigo-600" /> Upload an image to run local YOLO inference
            </span>
          )}
        </div>

        {/* Visibility Overlays Toggles */}
        <div className="flex items-center gap-1.5 ml-auto">
          <button
            id="toggle-bboxes"
            type="button"
            title="Toggle Bounding Boxes"
            onClick={() => setShowBBoxes(!showBBoxes)}
            className={`px-2.5 py-1.5 rounded text-xs font-bold border transition-colors flex items-center gap-1 uppercase tracking-wider ${
              showBBoxes
                ? 'bg-indigo-50 border-indigo-300 text-indigo-700'
                : 'bg-white border-slate-200 text-slate-500 hover:bg-slate-50'
            }`}
          >
            <Eye className="w-3.5 h-3.5" />
            <span className="hidden xl:inline">BBoxes</span>
          </button>

          <button
            id="toggle-labels"
            type="button"
            title="Toggle Class Labels"
            onClick={() => setShowLabels(!showLabels)}
            className={`px-2.5 py-1.5 rounded text-xs font-bold border transition-colors flex items-center gap-1 uppercase tracking-wider ${
              showLabels
                ? 'bg-indigo-50 border-indigo-300 text-indigo-700'
                : 'bg-white border-slate-200 text-slate-500 hover:bg-slate-50'
            }`}
          >
            <Tag className="w-3.5 h-3.5" />
            <span className="hidden xl:inline">Labels</span>
          </button>

          <button
            id="toggle-conf"
            type="button"
            title="Toggle Confidence Scores"
            onClick={() => setShowConfidence(!showConfidence)}
            className={`px-2.5 py-1.5 rounded text-xs font-bold border transition-colors flex items-center gap-1 uppercase tracking-wider ${
              showConfidence
                ? 'bg-indigo-50 border-indigo-300 text-indigo-700'
                : 'bg-white border-slate-200 text-slate-500 hover:bg-slate-50'
            }`}
          >
            <Percent className="w-3.5 h-3.5" />
            <span className="hidden xl:inline">Score</span>
          </button>

          <button
            id="toggle-ocr"
            type="button"
            title="Toggle OCR Text"
            onClick={() => setShowOcr(!showOcr)}
            className={`px-2.5 py-1.5 rounded text-xs font-bold border transition-colors flex items-center gap-1 uppercase tracking-wider ${
              showOcr
                ? 'bg-emerald-50 border-emerald-300 text-emerald-700'
                : 'bg-white border-slate-200 text-slate-500 hover:bg-slate-50'
            }`}
          >
            <FileSearch className="w-3.5 h-3.5" />
            <span className="hidden xl:inline">OCR</span>
          </button>

          <button
            id="btn-settings-toggle"
            type="button"
            title="Confidence Filter Threshold"
            onClick={() => setShowSettingsDrawer(!showSettingsDrawer)}
            className={`p-1.5 rounded text-xs font-bold border transition-colors ${
              showSettingsDrawer
                ? 'bg-slate-800 border-slate-800 text-white'
                : 'bg-white border-slate-200 text-slate-500 hover:bg-slate-50'
            }`}
          >
            <Sliders className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Threshold Slider Bar (Collapsible) */}
      {showSettingsDrawer && (
        <div className="px-4 py-2.5 bg-slate-50 border-b border-slate-200 flex items-center gap-4 text-xs">
          <span className="text-slate-600 font-bold uppercase tracking-wider text-[11px] whitespace-nowrap">
            Confidence Threshold: <span className="text-indigo-600 font-mono">{(confidenceThreshold * 100).toFixed(0)}%</span>
          </span>
          <input
            id="confidence-slider"
            type="range"
            min="0.2"
            max="0.95"
            step="0.05"
            value={confidenceThreshold}
            onChange={(e) => onConfidenceThresholdChange(parseFloat(e.target.value))}
            className="w-full accent-indigo-600 h-1.5 bg-slate-200 rounded-lg cursor-pointer"
          />
        </div>
      )}

      {/* Canvas Viewport Area */}
      <div
        className="relative bg-slate-900 m-3.5 rounded-xl border border-slate-300 min-h-[380px] sm:min-h-[460px] flex items-center justify-center p-2 sm:p-4 overflow-hidden select-none shadow-inner"
        onDragOver={(e) => e.preventDefault()}
        onDrop={handleDrop}
      >
        {/* Subtle grid pattern background */}
        <div
          className="absolute inset-0 opacity-20 pointer-events-none"
          style={{
            backgroundImage: `url("data:image/svg+xml,%3Csvg width='40' height='40' viewBox='0 0 40 40' xmlns='http://www.w3.org/2000/svg'%3E%3Cpath d='M0 0h40v40H0z' fill='none'/%3E%3Cpath d='M0 20h40M20 0v40' stroke='%23ffffff' stroke-width='0.5' stroke-opacity='0.3'/%3E%3C/svg%3E")`,
          }}
        />

        {currentImage ? (
          <div className="relative max-w-full max-h-[580px] flex items-center justify-center rounded-lg overflow-hidden shadow-2xl border border-slate-800 bg-slate-900/90 z-0">
            <canvas
              ref={canvasRef}
              className="max-w-full max-h-[560px] object-contain block cursor-crosshair transition-transform"
            />

            {/* Scanning Laser Animation during detection */}
            {isDetecting && (
              <div className="absolute inset-0 bg-indigo-500/10 pointer-events-none flex flex-col justify-between overflow-hidden">
                <div className="w-full h-1 bg-indigo-400 shadow-[0_0_15px_4px_#818cf8] animate-bounce duration-700" />
                <div className="absolute inset-0 flex items-center justify-center bg-slate-950/60 backdrop-blur-xs">
                  <div className="bg-white border border-slate-200 rounded-xl px-5 py-3 flex items-center gap-3 shadow-2xl text-slate-800">
                    <div className="w-5 h-5 border-2 border-indigo-600 border-t-transparent rounded-full animate-spin" />
                    <div>
                      <div className="text-xs font-black tracking-wider uppercase text-slate-900">RUNNING AI INFERENCE</div>
                      <div className="text-[11px] text-indigo-600 font-mono font-bold">YOLO CPU + Plate ROI + Tesseract OCR...</div>
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>
        ) : (
          <div
            onClick={() => fileInputRef.current?.click()}
            className="flex flex-col items-center justify-center border-2 border-dashed border-slate-700 hover:border-indigo-400 p-8 rounded-xl text-center cursor-pointer transition-colors max-w-md w-full bg-slate-900/60 z-10"
          >
            <div className="w-14 h-14 rounded-full bg-indigo-500/20 text-indigo-400 flex items-center justify-center mb-3">
              <Upload className="w-7 h-7" />
            </div>
            <h3 className="text-sm font-bold text-white mb-1 uppercase tracking-wider">Upload traffic image (JPG, PNG, WEBP)</h3>
            <p className="text-xs text-slate-400 mb-4">
              Drag and drop an image or click to choose a vehicle/license plate photo.
            </p>
            <span className="px-4 py-2 rounded-md bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-black uppercase tracking-wider shadow-sm">
              Browse Image
            </span>
          </div>
        )}

        {errorMessage && (
          <div className="absolute left-4 right-4 bottom-4 z-20 rounded-lg border border-red-300 bg-red-50 px-4 py-3 text-sm font-semibold text-red-700 shadow-lg">
            {errorMessage}
          </div>
        )}

        {/* HUD Sensor telemetry info overlay */}
        <div className="absolute bottom-3 right-3 hidden sm:flex flex-col gap-1 z-10">
          <div className="bg-black/70 backdrop-blur-md border border-white/20 px-2.5 py-1.5 rounded text-white font-mono text-[10px]">
            <div className="flex justify-between gap-3 text-slate-300"><span>RES:</span><span className="text-white font-bold">{detectionResult?.resolution || 'No image'}</span></div>
            <div className="flex justify-between gap-3 text-slate-300"><span>STATUS:</span><span className="text-emerald-400 font-bold">ONLINE</span></div>
          </div>
        </div>

        <input
          ref={fileInputRef}
          type="file"
          accept="image/jpeg,image/png,image/webp"
          onChange={handleFileChange}
          className="hidden"
        />
      </div>

      {/* Action Toolbar Bottom */}
      <div className="p-3.5 bg-white border-t border-slate-200 flex flex-wrap items-center justify-between gap-3">
        {/* Left Actions: Upload & Detect */}
        <div className="flex flex-wrap items-center gap-2">
          <button
            id="btn-upload-image"
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="bg-slate-900 text-white px-5 py-2 rounded-md text-[11px] font-black uppercase tracking-wider shadow-sm hover:bg-slate-800 transition-colors flex items-center gap-2"
          >
            <Upload className="w-3.5 h-3.5 text-slate-300" />
            <span>Upload Image</span>
          </button>

          <button
            id="btn-run-detect"
            type="button"
            onClick={onRunDetection}
            disabled={isDetecting || !currentImage}
            className={`px-5 py-2 rounded-md text-[11px] font-black uppercase tracking-wider flex items-center gap-2 transition-all shadow-sm ${
              isDetecting || !currentImage
                ? 'bg-slate-100 text-slate-400 border border-slate-200 cursor-not-allowed'
                : 'bg-indigo-600 hover:bg-indigo-700 text-white active:scale-98'
            }`}
          >
            <Play className={`w-3.5 h-3.5 fill-current ${isDetecting ? 'animate-spin' : ''}`} />
            <span>{isDetecting ? 'Detecting...' : 'Detect'}</span>
          </button>
        </div>

        {/* Right Actions: Download & Export */}
        <div className="flex items-center gap-2">
          <button
            id="btn-download-result"
            type="button"
            onClick={handleDownload}
            disabled={!detectionResult || isDetecting}
            className={`bg-white text-slate-900 border border-slate-300 px-5 py-2 rounded-md text-[11px] font-black uppercase tracking-wider hover:bg-slate-50 transition-colors flex items-center gap-2 ${
              !detectionResult || isDetecting ? 'opacity-40 cursor-not-allowed' : ''
            }`}
          >
            <Download className="w-3.5 h-3.5 text-slate-600" />
            <span>Export Frame</span>
          </button>
        </div>
      </div>
    </div>
  );
};
