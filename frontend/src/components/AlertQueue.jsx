import React, { useState, useMemo } from 'react';
import { AlertCard } from './AlertCard';
import { Shield, Filter, Search, SlidersHorizontal } from 'lucide-react';

export function AlertQueue({ alerts, onSelectEntity }) {
  const [filterType, setFilterType] = useState('all');
  const [searchTerm, setSearchTerm] = useState('');

  // Sorted and Filtered Alerts
  const filteredAlerts = useMemo(() => {
    return alerts
      .filter((alert) => {
        const matchesType = filterType === 'all' || alert.anomaly_type === filterType;
        const matchesSearch =
          !searchTerm ||
          alert.entity_id?.toLowerCase().includes(searchTerm.toLowerCase()) ||
          alert.anomaly_type?.toLowerCase().includes(searchTerm.toLowerCase());
        return matchesType && matchesSearch;
      })
      .sort((a, b) => b.risk_score - a.risk_score); // Ranked descending by risk score
  }, [alerts, filterType, searchTerm]);

  const attackCategories = [
    'all',
    'brute_force',
    'impossible_travel',
    'credential_stuffing',
    'lateral_movement',
    'device_spoofing',
    'low_and_slow_exfiltration',
    'insider_drift'
  ];

  return (
    <div className="bg-[#0B0F19] flex flex-col h-full">
      {/* Controls Bar */}
      <div className="bg-[#111827] border border-gray-800 rounded-xl p-4 mb-4 flex flex-wrap items-center justify-between gap-4 shadow-md">
        <div className="flex items-center space-x-2">
          <Shield className="w-5 h-5 text-blue-400" />
          <h2 className="text-base font-bold text-gray-100 uppercase tracking-wider">Ranked Alert Queue</h2>
          <span className="bg-blue-500/20 text-blue-400 text-xs px-2.5 py-0.5 rounded-full font-mono font-semibold border border-blue-500/30">
            {filteredAlerts.length} Flagged
          </span>
        </div>

        {/* Search & Filter Inputs */}
        <div className="flex flex-wrap items-center gap-3">
          <div className="relative">
            <Search className="w-4 h-4 text-gray-500 absolute left-3 top-2.5" />
            <input
              type="text"
              placeholder="Search entity or attack..."
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              className="bg-gray-900 border border-gray-700 rounded-lg pl-9 pr-3 py-1.5 text-xs text-gray-200 focus:outline-none focus:border-blue-500 w-48 font-mono"
            />
          </div>

          <div className="flex items-center space-x-1 bg-gray-900 border border-gray-700 rounded-lg px-2 py-1">
            <Filter className="w-3.5 h-3.5 text-gray-400" />
            <select
              value={filterType}
              onChange={(e) => setFilterType(e.target.value)}
              className="bg-transparent text-xs text-gray-200 focus:outline-none cursor-pointer capitalize font-mono"
            >
              {attackCategories.map((cat) => (
                <option key={cat} value={cat} className="bg-gray-900 text-gray-200">
                  {cat === 'all' ? 'All Attack Types' : cat.replace(/_/g, ' ')}
                </option>
              ))}
            </select>
          </div>
        </div>
      </div>

      {/* Alert Queue List */}
      {filteredAlerts.length === 0 ? (
        <div className="bg-[#111827] border border-gray-800 rounded-xl p-12 text-center flex flex-col items-center justify-center space-y-3 my-auto">
          <div className="w-12 h-12 rounded-full bg-blue-500/10 border border-blue-500/20 flex items-center justify-center animate-pulse">
            <Shield className="w-6 h-6 text-blue-400" />
          </div>
          <h3 className="text-base font-semibold text-gray-300">Monitoring WebSocket Live Stream...</h3>
          <p className="text-xs text-gray-500 max-w-sm">
            No alerts exceeding the risk threshold currently match your filters. New flagged events will rank automatically.
          </p>
        </div>
      ) : (
        <div className="space-y-3 overflow-y-auto pr-1">
          {filteredAlerts.map((alert, index) => (
            <AlertCard key={`${alert.entity_id}-${alert.timestamp}-${index}`} alert={alert} onSelectEntity={onSelectEntity} />
          ))}
        </div>
      )}
    </div>
  );
}
