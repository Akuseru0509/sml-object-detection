import React, { useState, useEffect } from 'react';
import { DEMO_VEHICLE_DATABASE } from '../data/sampleData';
import { DemoVehicleRecord } from '../types';
import {
  X,
  Database,
  Search,
  CheckCircle2,
  AlertCircle,
  Car,
  Calendar,
  User,
  Shield,
  Palette,
  FileCheck,
} from 'lucide-react';

interface DatabaseLookupModalProps {
  isOpen: boolean;
  onClose: () => void;
  initialPlate: string | null;
}

export const DatabaseLookupModal: React.FC<DatabaseLookupModalProps> = ({
  isOpen,
  onClose,
  initialPlate,
}) => {
  const [searchTerm, setSearchTerm] = useState('');
  const [currentRecord, setCurrentRecord] = useState<DemoVehicleRecord | null>(null);

  useEffect(() => {
    if (initialPlate) {
      setSearchTerm(initialPlate);
      findRecord(initialPlate);
    } else {
      // Default to first record
      const first = Object.values(DEMO_VEHICLE_DATABASE)[0];
      if (first) {
        setSearchTerm(first.plate);
        setCurrentRecord(first);
      }
    }
  }, [initialPlate, isOpen]);

  const findRecord = (plate: string) => {
    const cleanSearch = plate.trim().toUpperCase().replace(/[\s\.\-]/g, '');
    
    // Look for match in demo DB
    const found = Object.values(DEMO_VEHICLE_DATABASE).find((rec) => {
      const cleanPlate = rec.plate.toUpperCase().replace(/[\s\.\-]/g, '');
      return cleanPlate.includes(cleanSearch) || cleanSearch.includes(cleanPlate);
    });

    if (found) {
      setCurrentRecord(found);
    } else {
      // Generate simulated registration record for demo purposes
      setCurrentRecord({
        plate: plate.toUpperCase(),
        type: plate.includes('A') || plate.includes('H') || plate.includes('G') ? 'Car' : 'Motorcycle',
        model: 'Demo Registered Vehicle Model',
        color: 'Standard Black/White',
        ownerName: 'Chủ phương tiện (Demo)',
        registrationDate: '2023-05-10',
        status: 'Active / Registered',
        note: 'Registered in demo DB (Simulated entry for experiment demo).',
      });
    }
  };

  const handleSearchSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (searchTerm) {
      findRecord(searchTerm);
    }
  };

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-900/40 backdrop-blur-sm animate-in fade-in duration-200">
      <div className="bg-white border border-slate-200 rounded-2xl w-full max-w-xl shadow-2xl overflow-hidden flex flex-col max-h-[90vh]">
        {/* Header */}
        <div className="p-4 border-b border-slate-200 bg-white flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <div className="p-2 rounded-xl bg-indigo-50 text-indigo-600 border border-indigo-100">
              <Database className="w-5 h-5" />
            </div>
            <div>
              <h3 className="text-xs font-black text-slate-800 uppercase tracking-widest">
                DEMO VEHICLE DATABASE LOOKUP
              </h3>
              <p className="text-[11px] text-slate-500">
                Minh họa bước cuối trong pipeline: OCR Biển số ➔ Tra cứu cơ sở dữ liệu
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:text-slate-700 hover:bg-slate-100 transition-colors"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Search Bar */}
        <form onSubmit={handleSearchSubmit} className="p-4 border-b border-slate-200 bg-slate-50 flex gap-2">
          <div className="relative flex-1">
            <Search className="w-4 h-4 absolute left-3 top-3 text-slate-400" />
            <input
              type="text"
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              placeholder="Nhập biển số cần tra cứu (VD: 59A1-12345, 51H-98765)..."
              className="w-full pl-9 pr-3 py-2 bg-white border border-slate-200 rounded-xl text-xs text-slate-800 placeholder-slate-400 focus:outline-none focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500"
            />
          </div>
          <button
            type="submit"
            className="px-4 py-2 bg-indigo-600 hover:bg-indigo-700 text-white rounded-xl text-xs font-bold uppercase tracking-wider transition-colors flex items-center gap-1.5 shadow-sm"
          >
            <Search className="w-3.5 h-3.5" />
            <span>Tra cứu</span>
          </button>
        </form>

        {/* Result Content */}
        <div className="p-5 overflow-y-auto space-y-4">
          {currentRecord ? (
            <div className="space-y-4">
              {/* Plate Big Banner */}
              <div className="bg-slate-50 p-4 rounded-xl border border-slate-200 flex items-center justify-between">
                <div>
                  <div className="text-[10px] uppercase font-bold text-slate-400 tracking-wider">
                    License Plate (Biển số)
                  </div>
                  <div className="text-2xl font-black font-mono text-slate-900 tracking-widest mt-0.5">
                    {currentRecord.plate}
                  </div>
                </div>
                <div className="text-right">
                  <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-bold bg-emerald-50 text-emerald-700 border border-emerald-200 uppercase tracking-wider">
                    <CheckCircle2 className="w-3.5 h-3.5" />
                    {currentRecord.status}
                  </span>
                </div>
              </div>

              {/* Specs Grid */}
              <div className="grid grid-cols-2 gap-3 text-xs">
                <div className="p-3 bg-slate-50 rounded-xl border border-slate-200">
                  <div className="flex items-center gap-1.5 text-slate-400 mb-1">
                    <Car className="w-3.5 h-3.5 text-indigo-600" />
                    <span className="font-bold text-[10px] uppercase tracking-wider text-slate-500">Vehicle Type</span>
                  </div>
                  <div className="text-slate-800 font-bold">{currentRecord.type}</div>
                  <div className="text-slate-500 text-[11px] mt-0.5">{currentRecord.model}</div>
                </div>

                <div className="p-3 bg-slate-50 rounded-xl border border-slate-200">
                  <div className="flex items-center gap-1.5 text-slate-400 mb-1">
                    <Palette className="w-3.5 h-3.5 text-amber-500" />
                    <span className="font-bold text-[10px] uppercase tracking-wider text-slate-500">Color</span>
                  </div>
                  <div className="text-slate-800 font-bold">{currentRecord.color}</div>
                </div>

                <div className="p-3 bg-slate-50 rounded-xl border border-slate-200">
                  <div className="flex items-center gap-1.5 text-slate-400 mb-1">
                    <User className="w-3.5 h-3.5 text-indigo-600" />
                    <span className="font-bold text-[10px] uppercase tracking-wider text-slate-500">Owner</span>
                  </div>
                  <div className="text-slate-800 font-bold">{currentRecord.ownerName}</div>
                </div>

                <div className="p-3 bg-slate-50 rounded-xl border border-slate-200">
                  <div className="flex items-center gap-1.5 text-slate-400 mb-1">
                    <Calendar className="w-3.5 h-3.5 text-emerald-600" />
                    <span className="font-bold text-[10px] uppercase tracking-wider text-slate-500">Registered Date</span>
                  </div>
                  <div className="text-slate-800 font-mono font-semibold">{currentRecord.registrationDate}</div>
                </div>
              </div>

              {/* Note */}
              <div className="p-3 bg-indigo-50/50 rounded-xl border border-indigo-100 text-xs">
                <div className="flex items-center gap-1.5 text-indigo-700 font-bold text-[10px] uppercase tracking-wider mb-1">
                  <FileCheck className="w-3.5 h-3.5" />
                  <span>Database Note</span>
                </div>
                <p className="text-slate-700">{currentRecord.note}</p>
              </div>

              {/* Quick Sample Plates List to click */}
              <div className="pt-2">
                <div className="text-[10px] font-bold uppercase tracking-wider text-slate-400 mb-2">
                  Sample plates registered in Demo Database:
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {Object.keys(DEMO_VEHICLE_DATABASE).map((p) => (
                    <button
                      key={p}
                      type="button"
                      onClick={() => {
                        setSearchTerm(p);
                        findRecord(p);
                      }}
                      className={`px-2 py-1 rounded text-[11px] font-mono font-bold uppercase tracking-wider border transition-colors ${
                        currentRecord.plate === p
                          ? 'bg-indigo-600 text-white border-indigo-600 shadow-sm'
                          : 'bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100'
                      }`}
                    >
                      {p}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          ) : (
            <div className="p-8 text-center text-slate-400 text-xs">
              Nhập biển số ở trên để tra cứu thông tin xe.
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
