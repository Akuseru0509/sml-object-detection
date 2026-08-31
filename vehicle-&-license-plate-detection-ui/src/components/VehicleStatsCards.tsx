import React from 'react';
import { DetectionResult } from '../types';

interface VehicleStatsCardsProps {
  detectionResult: DetectionResult | null;
  mode: 'plate_only' | 'vehicle_and_plate';
}

export const VehicleStatsCards: React.FC<VehicleStatsCardsProps> = ({ detectionResult, mode }) => {
  const counts = detectionResult?.counts || {
    car: 0,
    motorcycle: 0,
    truck: 0,
    bus: 0,
    van: 0,
    license_plate: 0,
    license_plate_2line: 0,
  };

  const totalPlates = (counts.license_plate || 0) + (counts.license_plate_2line || 0);

  const statItems = [
    ...(mode === 'vehicle_and_plate'
      ? [
          {
            key: 'car',
            label: 'Passenger Car',
            count: counts.car || 0,
          },
          {
            key: 'truck',
            label: 'Truck',
            count: counts.truck || 0,
          },
          {
            key: 'van',
            label: 'Van',
            count: counts.van || 0,
          },
          {
            key: 'motorcycle',
            label: 'Motorcycle',
            count: counts.motorcycle || 0,
          },
          {
            key: 'bus',
            label: 'Bus',
            count: counts.bus || 0,
          },
        ]
      : []),
    {
      key: 'plates',
      label: 'License Plates',
      count: totalPlates,
    },
  ];

  return (
    <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm">
      <div className="flex items-center justify-between mb-4">
        <h2 className="text-[10px] font-black text-slate-400 uppercase tracking-widest">
          Vehicle Census
        </h2>
        {detectionResult && (
          <span className="text-[10px] font-mono font-bold text-slate-500 bg-slate-100 px-2 py-0.5 rounded border border-slate-200 uppercase tracking-wider">
            Total: {detectionResult.totalVehicles} Vehicles • {detectionResult.totalPlates} Plates
          </span>
        )}
      </div>

      <div className="grid grid-cols-2 gap-3">
        {statItems.map((item) => {
          const formatted = String(item.count).padStart(2, '0');
          const isZero = item.count === 0;

          return (
            <div
              key={item.key}
              className="p-3 bg-slate-50 border border-slate-100 rounded-lg flex flex-col justify-between"
            >
              <div className="text-[10px] text-slate-500 font-bold uppercase tracking-wider">
                {item.label}
              </div>
              <div
                className={`text-2xl font-black font-mono mt-1 ${
                  isZero ? 'text-slate-300' : 'text-indigo-600'
                }`}
              >
                {formatted}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
