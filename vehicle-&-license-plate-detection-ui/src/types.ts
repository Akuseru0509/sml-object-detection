export type VehicleClass =
  | 'car'
  | 'motorcycle'
  | 'truck'
  | 'bus'
  | 'van'
  | 'license_plate'
  | 'license_plate_2line';

export type DetectionMode = 'plate_only' | 'vehicle_and_plate';
export type DetectionModel = 'yolo' | 'detr';

export interface BoundingBox {
  id: string;
  class: VehicleClass;
  confidence: number;
  x: number; // percentage (0 to 100) or pixel coordinates
  y: number;
  width: number;
  height: number;
  ocrText?: string;
  ocrConfidence?: number;
  plateType?: '1-line' | '2-line';
  color?: string;
  vehicleType?: string;
  cropUrl?: string;
  debug?: {
    ocrCandidates?: Array<{
      engine?: string;
      variant?: string;
      text?: string;
      rawResponse?: string;
      normalizedText?: string;
      score?: number;
      sentImageDataUrl?: string;
      sentImageSize?: {
        width: number;
        height: number;
      };
      error?: string;
    }>;
    [key: string]: unknown;
  };
}

export interface DetectionResult {
  detections: BoundingBox[];
  inferenceTimeMs: number;
  preprocessTimeMs: number;
  postprocessTimeMs: number;
  totalTimeMs: number;
  fps: number;
  imageWidth: number;
  imageHeight: number;
  modelName: string;
  resolution: string;
  counts: Record<VehicleClass, number>;
  totalVehicles: number;
  totalPlates: number;
  timestamp: string;
  ocrEngine?: string;
  coordinateFormat?: string;
}

export interface DemoVehicleRecord {
  plate: string;
  type: string;
  model: string;
  color: string;
  ownerName: string;
  registrationDate: string;
  status: 'Active / Registered' | 'Expired Registration' | 'Special Permit' | 'VIP';
  note: string;
}

export interface SamplePreset {
  id: string;
  title: string;
  badge: string;
  description: string;
  imageUrl: string;
  mode1Detections: BoundingBox[];
  mode2Detections: BoundingBox[];
  mockInferenceMs: number;
}
