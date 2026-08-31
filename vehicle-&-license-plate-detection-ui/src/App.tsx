import React, { useState } from 'react';
import { DetectionMode, DetectionModel, DetectionResult } from './types';
import { runDetectionPipeline } from './utils/detector';
import { Header } from './components/Header';
import { PipelineFlow } from './components/PipelineFlow';
import { ImageViewer } from './components/ImageViewer';
import { VehicleStatsCards } from './components/VehicleStatsCards';
import { DetectionResultsTable } from './components/DetectionResultsTable';
import { PlateOcrCard } from './components/PlateOcrCard';
import { DatabaseLookupModal } from './components/DatabaseLookupModal';
import { InferenceStatsBar } from './components/InferenceStatsBar';

export default function App() {
  const [mode, setMode] = useState<DetectionMode>('vehicle_and_plate');
  const [model, setModel] = useState<DetectionModel>('yolo');
  const [activePresetId] = useState<string | null>(null);
  const [currentImage, setCurrentImage] = useState<string | null>(null);
  const [currentFile, setCurrentFile] = useState<File | null>(null);
  const [detectionResult, setDetectionResult] = useState<DetectionResult | null>(null);
  const [isDetecting, setIsDetecting] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [confidenceThreshold, setConfidenceThreshold] = useState<number>(0.25);

  // Cross-component hover and selection sync
  const [hoveredDetectionId, setHoveredDetectionId] = useState<string | null>(null);
  const [selectedDetectionId, setSelectedDetectionId] = useState<string | null>(null);

  // Demo DB lookup modal
  const [isLookupOpen, setIsLookupOpen] = useState<boolean>(false);
  const [lookupPlate, setLookupPlate] = useState<string | null>(null);

  const handleModeChange = async (newMode: DetectionMode) => {
    setMode(newMode);
    if (currentFile) {
      await runDetection(currentFile, newMode, confidenceThreshold, model);
    }
  };

  const handleModelChange = async (newModel: DetectionModel) => {
    setModel(newModel);
    if (currentFile) {
      await runDetection(currentFile, mode, confidenceThreshold, newModel);
    }
  };

  const handleUploadImage = (file: File) => {
    const reader = new FileReader();
    reader.onload = (e) => {
      const dataUrl = e.target?.result as string;
      setCurrentImage(dataUrl);
      setCurrentFile(file);
      setDetectionResult(null);
      setErrorMessage(null);
    };
    reader.readAsDataURL(file);
  };

  const handleRunDetection = async () => {
    if (!currentFile) return;
    await runDetection(currentFile, mode, confidenceThreshold, model);
  };

  const runDetection = async (
    file: File,
    selectedMode: DetectionMode,
    confidence: number,
    selectedModel: DetectionModel
  ) => {
    setIsDetecting(true);
    setErrorMessage(null);
    try {
      const result = await runDetectionPipeline(file, selectedMode, confidence, selectedModel);
      setDetectionResult(result);
    } catch (error) {
      setDetectionResult(null);
      setErrorMessage(error instanceof Error ? error.message : 'Detection failed.');
    } finally {
      setIsDetecting(false);
    }
  };

  const handleLookupPlate = (plateText: string) => {
    setLookupPlate(plateText);
    setIsLookupOpen(true);
  };

  return (
    <div className="min-h-screen bg-[#F8FAFC] text-slate-900 flex flex-col font-sans selection:bg-indigo-600 selection:text-white">
      {/* Top Header Navigation */}
      <Header
        mode={mode}
        model={model}
        onModeChange={handleModeChange}
        onModelChange={handleModelChange}
        isDetecting={isDetecting}
      />

      {/* Interactive Pipeline Steps Indicator */}
      <PipelineFlow mode={mode} isDetecting={isDetecting} />

      {/* Main Grid Content */}
      <main className="flex-1 max-w-7xl w-full mx-auto p-4 sm:p-6 flex flex-col gap-6">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Left Column (Canvas & Image Controls): 7 Columns on Large Screens */}
          <section className="lg:col-span-7 flex flex-col gap-5">
            <ImageViewer
              currentImage={currentImage}
              presets={[]}
              activePresetId={activePresetId}
              detectionResult={detectionResult}
              isDetecting={isDetecting}
              errorMessage={errorMessage}
              confidenceThreshold={confidenceThreshold}
              onConfidenceThresholdChange={setConfidenceThreshold}
              hoveredDetectionId={hoveredDetectionId}
              selectedDetectionId={selectedDetectionId}
              onSelectPreset={() => undefined}
              onUploadImage={handleUploadImage}
              onRunDetection={handleRunDetection}
              onSelectDetection={setSelectedDetectionId}
              onHoverDetection={setHoveredDetectionId}
            />

            {/* License Plate Crops & OCR Gallery */}
            {detectionResult && detectionResult.detections.length > 0 && (
              <PlateOcrCard
                currentImage={currentImage}
                detections={detectionResult.detections}
                onLookupPlate={handleLookupPlate}
                onHoverDetection={setHoveredDetectionId}
                hoveredDetectionId={hoveredDetectionId}
              />
            )}
          </section>

          {/* Right Column (Results Table & Class Counts): 5 Columns */}
          <section className="lg:col-span-5 flex flex-col gap-5">
            {/* Vehicle & Plate Counts */}
            <VehicleStatsCards detectionResult={detectionResult} mode={mode} />

            {/* Detection Results Table */}
            <DetectionResultsTable
              detectionResult={detectionResult}
              hoveredDetectionId={hoveredDetectionId}
              selectedDetectionId={selectedDetectionId}
              onHoverDetection={setHoveredDetectionId}
              onSelectDetection={setSelectedDetectionId}
              onLookupPlate={handleLookupPlate}
            />
          </section>
        </div>
      </main>

      {/* Bottom Performance & Inference Stats Bar */}
      <InferenceStatsBar detectionResult={detectionResult} />

      {/* Demo Vehicle Database Lookup Modal */}
      <DatabaseLookupModal
        isOpen={isLookupOpen}
        onClose={() => setIsLookupOpen(false)}
        initialPlate={lookupPlate}
      />
    </div>
  );
}
