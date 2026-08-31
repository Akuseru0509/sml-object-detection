import { DetectionMode, DetectionModel, DetectionResult } from '../types';

export const runDetectionPipeline = async (
  imageFile: File,
  mode: DetectionMode,
  confidence = 0.25,
  model: DetectionModel = 'yolo'
): Promise<DetectionResult> => {
  const formData = new FormData();
  formData.append('image', imageFile);
  formData.append('mode', mode);
  formData.append('confidence', String(confidence));
  formData.append('model', model);

  const response = await fetch('/api/detect', {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    let message = 'Detection failed. Check that the backend is running.';
    try {
      const error = await response.json();
      message = error.detail || message;
    } catch {
      // Keep the default message when the backend returns a non-JSON error.
    }
    throw new Error(message);
  }

  return response.json() as Promise<DetectionResult>;
};
