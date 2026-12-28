import { isPagesPreview } from '../utils/pagesPreview'
import { Activity, Brain, BarChart3, LineChart as LineChartIcon, AlertTriangle, CheckCircle, Server, Database } from 'lucide-react'
import { XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, AreaChart, Area, PieChart, Pie, Cell } from 'recharts'
import { connectionStatus, systemMetrics, unavailableMessage, usePerformanceMonitor } from './usePerformanceMonitor'

const PerformanceDashboard = () => {
  const preview = isPagesPreview()
  const { performanceData, realTimeData, isLive, toggleUpdates, systemStatus } = usePerformanceMonitor(!preview)
  const status = connectionStatus(isLive, systemStatus)
  const metrics = systemMetrics(performanceData)
  const offlineMessage = systemStatus === 'offline' ? unavailableMessage(performanceData, isLive) : null

  // Mock data for algorithm performance
  const algorithmPerformance = [
    { name: 'Quality Scorer', calls: 1247, success: 99.1, avgTime: 28.6, color: '#3b82f6' },
    { name: 'Diffusion Model', calls: 856, success: 97.8, avgTime: 83.2, color: '#10b981' },
    { name: 'DPO Training', calls: 234, success: 95.7, avgTime: 1024, color: '#f59e0b' },
    { name: 'Multi-turn Editor', calls: 589, success: 98.3, avgTime: 148.3, color: '#8b5cf6' },
    { name: 'Core ML', calls: 342, success: 99.7, avgTime: 45.2, color: '#ec4899' },
    { name: 'Baseline', calls: 987, success: 100, avgTime: 12.3, color: '#6b7280' },
    { name: 'Feature Extraction', calls: 1456, success: 98.9, avgTime: 8.7, color: '#14b8a6' }
  ]

  // Prepare data for pie chart
  const pieData = algorithmPerformance.map(algo => ({
    name: algo.name,
    value: algo.calls,
    fill: algo.color
  }))

  return (
    <div className="lg:ml-80 min-h-screen bg-[#101719] text-white">
      <div className="max-w-7xl mx-auto px-5 md:px-10 pt-24 lg:pt-14 pb-14">
        {/* Header */}
        <div className="max-w-4xl mx-auto mb-12">
          <div>
            <div className="font-mono text-xs tracking-widest text-teal-300 mb-4">EDITJUDGE / IMAGE QUALITY</div>
            <h1 className="text-4xl md:text-5xl font-semibold mb-4 flex items-center gap-4">
              <Activity className="w-12 h-12" />
              {preview ? 'Algorithm comparison' : 'Performance Monitoring'}
            </h1>
            <p className="text-xl text-gray-300 max-w-2xl mx-auto">
              {preview
                ? 'Compare request volume and run time across seven example workloads. Live monitoring requires the local API.'
                : 'System performance samples and example algorithm metrics'}
            </p>

            {!preview && (
              <>
                <div className="mt-6 flex justify-center">
                  <div role="status" className={`px-4 py-2 rounded-full glass border flex items-center gap-2 ${status.color}`}>
                    <div className={`w-3 h-3 rounded-full bg-current ${isLive ? 'motion-safe:animate-pulse' : ''}`}></div>
                    <span className="text-sm font-bold">
                      {status.label}
                    </span>
                  </div>
                </div>
                {performanceData?.data_source === 'demo' && (
                  <p className="mt-4 text-amber-300">Demo data: these samples are simulated, not measured system performance.</p>
                )}
                {offlineMessage && (
                  <p role="alert" className="mt-4 text-red-300">{offlineMessage}</p>
                )}
              </>
            )}
          </div>
        </div>

        {!preview && (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6 mb-12">
            {metrics.map((metric, index) => (
              <MetricCard
                key={metric.name}
                title={metric.name}
                value={metric.value}
                unit={metric.unit}
                color={metric.color}
                delay={index * 100}
              />
            ))}
          </div>
        )}

        {/* Main Charts Section */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8 mb-12">
          {preview ? (
            <div className="glass rounded-3xl p-6 md:p-8">
              <h2 className="text-2xl font-bold mb-2">Average run time</h2>
              <p className="text-gray-400 mb-6">Illustrative milliseconds per request</p>
              <ol className="space-y-4">
                {[...algorithmPerformance].sort((a, b) => b.avgTime - a.avgTime).map(row => (
                  <li key={row.name}>
                    <div className="flex flex-wrap justify-between gap-1 text-sm">
                      <span>{row.name}</span>
                      <span className="font-mono text-teal-200">{row.avgTime} ms</span>
                    </div>
                    <div className="mt-2 h-2 bg-white/10 rounded">
                      <div className="bg-teal-300 h-full rounded" style={{ width: (row.avgTime / Math.max(...algorithmPerformance.map(item => item.avgTime))) * 100 + '%' }} />
                    </div>
                  </li>
                ))}
              </ol>
            </div>
          ) : (
            <div className="glass rounded-3xl p-8">
              <div className="flex justify-between items-start mb-6">
                <div>
                  <h2 className="text-2xl font-bold text-white mb-2 flex items-center gap-3">
                    <LineChartIcon className="w-6 h-6 text-blue-400" />
                    Performance Samples
                  </h2>
                  <p className="text-gray-400">One sample per successful API update</p>
                </div>
                <button
                  type="button"
                  onClick={toggleUpdates}
                  aria-label={isLive ? 'Pause updates' : 'Resume updates'}
                  aria-pressed={isLive}
                  className={`px-4 py-2 rounded-lg font-medium transition-all ${
                    isLive
                      ? 'bg-green-500/20 text-green-400 border border-green-500/30'
                      : 'bg-gray-500/20 text-gray-400 border border-gray-500/30'
                  }`}
                >
                  {isLive ? 'Pause' : 'Resume'}
                </button>
              </div>

              <ResponsiveContainer width="100%" height={300}>
                <AreaChart data={realTimeData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#ffffff10" />
                  <XAxis
                    dataKey="timestamp"
                    tick={{ fill: '#9ca3af', fontSize: 12 }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <YAxis
                    tick={{ fill: '#9ca3af', fontSize: 12 }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: 'rgba(17, 24, 39, 0.95)',
                      border: '1px solid rgba(255, 255, 255, 0.1)',
                      borderRadius: '8px',
                      fontSize: '12px'
                    }}
                  />
                  <Area
                    type="monotone"
                    dataKey="cpu"
                    stackId="1"
                    stroke="#3b82f6"
                    fill="#3b82f6"
                    fillOpacity={0.3}
                    name="CPU %"
                  />
                  <Area
                    type="monotone"
                    dataKey="memory"
                    stackId="2"
                    stroke="#10b981"
                    fill="#10b981"
                    fillOpacity={0.3}
                    name="Memory %"
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          )}

          {/* Algorithm Distribution */}
          <div className="glass rounded-3xl p-8">
            <div className="flex justify-between items-start mb-6">
              <div>
                <h2 className="text-2xl font-bold text-white mb-2 flex items-center gap-3">
                  <BarChart3 className="w-6 h-6 text-teal-300" />
                  Algorithm Usage
                </h2>
                <p className="text-gray-400">Demo request distribution; these counts are illustrative.</p>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-6">
              <ResponsiveContainer width="100%" height={200}>
                <PieChart>
                  <Pie
                    data={pieData}
                    cx="50%"
                    cy="50%"
                    innerRadius={40}
                    outerRadius={80}
                    paddingAngle={5}
                    dataKey="value"
                  >
                    {pieData.map(entry => (
                      <Cell key={entry.name} fill={entry.fill} />
                    ))}
                  </Pie>
                  <Tooltip
                    contentStyle={{
                      backgroundColor: 'rgba(17, 24, 39, 0.95)',
                      border: '1px solid rgba(255, 255, 255, 0.1)',
                      borderRadius: '8px',
                      fontSize: '12px'
                    }}
                    formatter={(value, name) => [`${value} calls`, name]}
                  />
                </PieChart>
              </ResponsiveContainer>

              <div className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,12rem),1fr))] gap-3">
                {algorithmPerformance.map(algo => (
                  <div key={algo.name} className="flex items-center justify-between gap-2 p-3 glass rounded-lg">
                    <div>
                      <div className="text-sm font-semibold text-white">{algo.name}</div>
                      <div className="text-xs text-gray-400">{algo.calls} calls</div>
                    </div>
                    <div className={`px-2 py-1 rounded-full text-xs font-medium flex items-center gap-1 ${
                      algo.success >= 99 ? 'bg-green-500/20 text-green-400' :
                      algo.success >= 95 ? 'bg-yellow-500/20 text-yellow-400' :
                      'bg-red-500/20 text-red-400'
                    }`}>
                      <CheckCircle className="w-3 h-3" />
                      {algo.success.toFixed(1)}%
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>

        {/* Algorithm Performance Table */}
        <div className="glass rounded-3xl p-8">
          <h2 className="text-2xl font-bold text-white mb-2 flex items-center gap-3">
            <Brain className="w-6 h-6 text-teal-300" />
            Sample Algorithm Performance Metrics
          </h2>
          <p className="text-amber-300 mb-6">Demonstration values, not measured algorithm results.</p>

          <div className="overflow-x-auto">
            <table className="w-full">
              <thead>
                <tr className="border-b border-white/10">
                  <th scope="col" className="text-left py-4 pr-6 text-gray-400 font-medium">Algorithm</th>
                  <th scope="col" className="text-right py-4 px-6 text-gray-400 font-medium">Total Calls</th>
                  <th scope="col" className="text-right py-4 px-6 text-gray-400 font-medium">Success Rate</th>
                  <th scope="col" className="text-right py-4 px-6 text-gray-400 font-medium">Avg Response</th>
                </tr>
              </thead>
              <tbody>
                {algorithmPerformance.map(algo => (
                  <tr key={algo.name} className="border-b border-white/5 hover:bg-white/5 transition-colors">
                    <td className="py-4 pr-6">
                      <div className="flex items-center gap-3">
                        <div
                          className="w-3 h-3 rounded-full"
                          style={{ backgroundColor: algo.color }}
                        ></div>
                        <span className="font-medium text-white">{algo.name}</span>
                      </div>
                    </td>
                    <td className="text-right py-4 px-6 text-white font-mono">
                      {algo.calls.toLocaleString()}
                    </td>
                    <td className="text-right py-4 px-6">
                      <span className={`px-2 py-1 rounded-full text-xs font-medium ${
                        algo.success >= 99 ? 'bg-green-500/20 text-green-400' :
                        algo.success >= 95 ? 'bg-yellow-500/20 text-yellow-400' :
                        'bg-red-500/20 text-red-400'
                      }`}>
                        {algo.success.toFixed(1)}%
                      </span>
                    </td>
                    <td className="text-right py-4 px-6 text-white font-mono">
                      {algo.avgTime.toFixed(1)}ms
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {!preview && (
          <div className="mt-12 grid grid-cols-1 md:grid-cols-3 gap-6">
            <StatusCard
              title="System Uptime"
              value={performanceData ? `${performanceData.uptime.toFixed(1)}%` : '—'}
              icon={<Server className="w-5 h-5" />}
            />
            <StatusCard
              title="Active Models"
              value={performanceData?.models_loaded ?? '—'}
              icon={<Database className="w-5 h-5" />}
            />
            <StatusCard
              title="Error Rate"
              value={performanceData ? `${(performanceData.error_rate * 100).toFixed(2)}%` : '—'}
              icon={<AlertTriangle className="w-5 h-5" />}
            />
          </div>
        )}
      </div>
    </div>
  )
}

const MetricCard = ({ title, value, unit, color, delay = 0 }) => (
  <div
    className="glass rounded-2xl p-6 hover:scale-105 transition-all duration-300 card-hover"
    style={{ animationDelay: `${delay}ms` }}
  >
    <div className="flex items-center justify-between mb-4">
      <div className="text-sm font-medium text-gray-400">{title}</div>
      <div
        className="w-3 h-3 rounded-full motion-safe:animate-pulse"
        style={{ backgroundColor: color }}
      ></div>
    </div>

    <div className="flex items-end gap-2">
      <div
        className="text-3xl font-bold"
        style={{ color }}
      >
        {value.toFixed(1)}
      </div>
      <div className="text-sm text-gray-400 pb-1">{unit}</div>
    </div>

  </div>
)

const StatusCard = ({ title, value, icon }) => (
  <div className="glass rounded-xl p-6 text-center">
    <div className="inline-flex items-center justify-center w-12 h-12 rounded-full mb-4 bg-blue-500/20">
      {icon}
    </div>
    <h3 className="text-lg font-semibold text-white mb-2">{title}</h3>
    <p className="text-2xl font-bold text-blue-400">
      {value}
    </p>
  </div>
)

export default PerformanceDashboard
