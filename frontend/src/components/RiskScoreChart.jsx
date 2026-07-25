import React, { useMemo } from 'react';
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid
} from 'recharts';

export function RiskScoreChart({ alerts }) {
  // Chart Data 1: Risk score trend over time
  const trendData = useMemo(() => {
    return alerts
      .slice(0, 30)
      .reverse()
      .map((a, i) => ({
        index: i + 1,
        entity: a.entity_id,
        score: Math.round(a.risk_score * 100),
        time: a.timestamp ? new Date(a.timestamp).toLocaleTimeString() : ''
      }));
  }, [alerts]);

  // Chart Data 2: Attack type breakdown count
  const typeDistributionData = useMemo(() => {
    const counts = {};
    alerts.forEach((a) => {
      const type = a.anomaly_type || 'unclassified';
      counts[type] = (counts[type] || 0) + 1;
    });
    return Object.entries(counts).map(([name, count]) => ({
      name: name.replace(/_/g, ' '),
      count
    }));
  }, [alerts]);

  if (alerts.length === 0) {
    return (
      <div className="bg-[#111827] border border-gray-800 rounded-xl p-6 text-center text-xs text-gray-500 font-mono">
        Waiting for stream events to populate threat analytics charts...
      </div>
    );
  }

  return (
    <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
      {/* Risk Score Trend Chart */}
      <div className="bg-[#111827] border border-gray-800 rounded-xl p-4 shadow-md">
        <h3 className="text-xs font-bold text-gray-300 uppercase tracking-wider mb-3">
          Real-Time Anomaly Risk Score Trend
        </h3>
        <div className="h-44 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={trendData}>
              <defs>
                <linearGradient id="riskGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#EF4444" stopOpacity={0.4} />
                  <stop offset="95%" stopColor="#EF4444" stopOpacity={0.0} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="#1F2937" />
              <XAxis dataKey="index" stroke="#6B7280" tick={{ fontSize: 10 }} />
              <YAxis domain={[0, 100]} stroke="#6B7280" tick={{ fontSize: 10 }} />
              <Tooltip
                contentStyle={{ backgroundColor: '#1F2937', borderColor: '#374151', borderRadius: '8px', fontSize: '12px' }}
                itemStyle={{ color: '#F3F4F6' }}
              />
              <Area type="monotone" dataKey="score" stroke="#EF4444" fillOpacity={1} fill="url(#riskGrad)" strokeWidth={2} />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Attack Category Breakdown Bar Chart */}
      <div className="bg-[#111827] border border-gray-800 rounded-xl p-4 shadow-md">
        <h3 className="text-xs font-bold text-gray-300 uppercase tracking-wider mb-3">
          Flagged Attack Taxonomy Distribution
        </h3>
        <div className="h-44 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={typeDistributionData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1F2937" />
              <XAxis dataKey="name" stroke="#6B7280" tick={{ fontSize: 9 }} interval={0} angle={-15} textAnchor="end" />
              <YAxis stroke="#6B7280" tick={{ fontSize: 10 }} />
              <Tooltip
                contentStyle={{ backgroundColor: '#1F2937', borderColor: '#374151', borderRadius: '8px', fontSize: '12px' }}
                itemStyle={{ color: '#F3F4F6' }}
              />
              <Bar dataKey="count" fill="#3B82F6" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
