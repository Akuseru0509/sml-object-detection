import { BoundingBox } from '../types';
import { CLASS_CONFIG } from '../data/sampleData';

export interface RenderOptions {
  showBBoxes: boolean;
  showLabels: boolean;
  showConfidence: boolean;
  showOcr: boolean;
  hoveredId: string | null;
  selectedId: string | null;
  minConfidence: number;
  classFilters: Record<string, boolean>;
}

/**
 * Draws the source image and overlays bounding boxes on the target canvas
 */
export const renderDetectionCanvas = (
  canvas: HTMLCanvasElement,
  image: HTMLImageElement,
  detections: BoundingBox[],
  options: RenderOptions
) => {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const width = image.naturalWidth || image.width;
  const height = image.naturalHeight || image.height;

  canvas.width = width;
  canvas.height = height;

  // Draw background image
  ctx.clearRect(0, 0, width, height);
  ctx.drawImage(image, 0, 0, width, height);

  if (!options.showBBoxes) return;

  // Filter detections
  const activeDetections = detections.filter(
    (d) => d.confidence >= options.minConfidence && options.classFilters[d.class] !== false
  );

  activeDetections.forEach((det) => {
    const isHovered = options.hoveredId === det.id;
    const isSelected = options.selectedId === det.id;
    const isPlate = det.class === 'license_plate' || det.class === 'license_plate_2line';
    
    // Pixel coordinates from percentage
    const x = (det.x / 100) * width;
    const y = (det.y / 100) * height;
    const w = (det.width / 100) * width;
    const h = (det.height / 100) * height;

    const classConfig = CLASS_CONFIG[det.class] || { hex: '#3b82f6', label: det.class };
    const strokeColor = classConfig.hex;

    // Draw box shadow if highlighted
    if (isHovered || isSelected) {
      ctx.save();
      ctx.shadowColor = strokeColor;
      ctx.shadowBlur = 16;
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = isPlate ? 4 : 5;
      ctx.strokeRect(x, y, w, h);
      ctx.restore();
    }

    // Draw main box
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = isHovered || isSelected ? 3.5 : isPlate ? 3 : 2.5;
    ctx.strokeRect(x, y, w, h);

    // Subtle background tint for plate or vehicles
    ctx.fillStyle = isHovered || isSelected ? `${strokeColor}25` : `${strokeColor}10`;
    ctx.fillRect(x, y, w, h);

    // Corner decorative markers
    const markerLen = Math.min(12, w / 4, h / 4);
    ctx.lineWidth = 3.5;
    ctx.strokeStyle = '#ffffff';
    // Top-left
    ctx.beginPath();
    ctx.moveTo(x, y + markerLen);
    ctx.lineTo(x, y);
    ctx.lineTo(x + markerLen, y);
    ctx.stroke();
    // Top-right
    ctx.beginPath();
    ctx.moveTo(x + w - markerLen, y);
    ctx.lineTo(x + w, y);
    ctx.lineTo(x + w, y + markerLen);
    ctx.stroke();
    // Bottom-left
    ctx.beginPath();
    ctx.moveTo(x, y + h - markerLen);
    ctx.lineTo(x, y + h);
    ctx.lineTo(x + markerLen, y + h);
    ctx.stroke();
    // Bottom-right
    ctx.beginPath();
    ctx.moveTo(x + w - markerLen, y + h);
    ctx.lineTo(x + w, y + h);
    ctx.lineTo(x + w, y + h - markerLen);
    ctx.stroke();

    // Prepare label text
    if (options.showLabels || options.showConfidence || (options.showOcr && det.ocrText)) {
      let labelText = '';
      if (options.showLabels) {
        labelText += classConfig.label;
      }
      if (options.showConfidence) {
        labelText += labelText ? ` ${(det.confidence * 100).toFixed(0)}%` : `${(det.confidence * 100).toFixed(0)}%`;
      }
      if (options.showOcr && det.ocrText) {
        labelText += ` • [${det.ocrText}]`;
      }

      // Font calculations
      const fontSize = Math.max(13, Math.min(22, Math.floor(width / 60)));
      ctx.font = `600 ${fontSize}px ui-sans-serif, system-ui, -apple-system, sans-serif`;
      const textMetrics = ctx.measureText(labelText);
      const textWidth = textMetrics.width;
      const tagHeight = fontSize + 8;
      const tagPadding = 8;

      let tagY = y - tagHeight;
      if (tagY < 4) {
        tagY = y + 4; // place inside box if near top edge
      }

      // Tag background
      ctx.fillStyle = isHovered || isSelected ? strokeColor : '#0f172aee';
      ctx.beginPath();
      const radius = 4;
      const tagW = textWidth + tagPadding * 2;
      ctx.roundRect ? ctx.roundRect(x, tagY, tagW, tagHeight, radius) : ctx.rect(x, tagY, tagW, tagHeight);
      ctx.fill();

      // Tag border
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = 1.5;
      ctx.stroke();

      // Tag text
      ctx.fillStyle = '#ffffff';
      ctx.textBaseline = 'middle';
      ctx.fillText(labelText, x + tagPadding, tagY + tagHeight / 2);
    }
  });
};

/**
 * Crops a license plate area from an image and returns a base64 Data URL for display
 */
export const cropDetectionBox = (
  image: HTMLImageElement,
  box: BoundingBox,
  paddingPercent: number = 0.05
): string => {
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  if (!ctx) return '';

  const imgW = image.naturalWidth || image.width;
  const imgH = image.naturalHeight || image.height;

  let x = (box.x / 100) * imgW;
  let y = (box.y / 100) * imgH;
  let w = (box.width / 100) * imgW;
  let h = (box.height / 100) * imgH;

  // Add padding
  const padX = w * paddingPercent;
  const padY = h * paddingPercent;
  x = Math.max(0, x - padX);
  y = Math.max(0, y - padY);
  w = Math.min(imgW - x, w + padX * 2);
  h = Math.min(imgH - y, h + padY * 2);

  canvas.width = Math.max(1, Math.round(w));
  canvas.height = Math.max(1, Math.round(h));

  ctx.drawImage(image, x, y, w, h, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL('image/png');
};

/**
 * Downloads the annotated canvas with an added info banner
 */
export const exportAnnotatedImage = (
  canvas: HTMLCanvasElement,
  inferenceTime: number,
  modelName: string
) => {
  const exportCanvas = document.createElement('canvas');
  const ctx = exportCanvas.getContext('2d');
  if (!ctx) return;

  const bannerHeight = 44;
  exportCanvas.width = canvas.width;
  exportCanvas.height = canvas.height + bannerHeight;

  // Draw original annotated canvas
  ctx.drawImage(canvas, 0, 0);

  // Draw metadata footer banner
  ctx.fillStyle = '#0f172a';
  ctx.fillRect(0, canvas.height, exportCanvas.width, bannerHeight);

  ctx.fillStyle = '#38bdf8';
  ctx.font = 'bold 15px ui-sans-serif, system-ui, sans-serif';
  ctx.textBaseline = 'middle';
  ctx.fillText('VEHICLE & LICENSE PLATE AI DETECTION', 16, canvas.height + bannerHeight / 2);

  const statsText = `Model: ${modelName} | Latency: ${inferenceTime.toFixed(1)}ms | Time: ${new Date().toLocaleTimeString()}`;
  ctx.fillStyle = '#94a3b8';
  ctx.font = '13px monospace';
  const statsMetrics = ctx.measureText(statsText);
  ctx.fillText(statsText, exportCanvas.width - statsMetrics.width - 16, canvas.height + bannerHeight / 2);

  // Trigger download
  const link = document.createElement('a');
  link.download = `detected_vehicle_plate_${Date.now()}.png`;
  link.href = exportCanvas.toDataURL('image/png');
  link.click();
};
