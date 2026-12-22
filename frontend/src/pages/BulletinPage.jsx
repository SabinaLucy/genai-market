import '../styles/intelligence.css'
import PageHeader   from '../components/PageHeader'
import BulletinCard from '../components/BulletinCard'

export default function BulletinPage({ bulletin, latest }) {
  return (
    <div className="fade-up vi-page">
      <PageHeader title="AI Intelligence" subtitle="Market insights, uncertainty, and financial news" page="bulletin" regime={latest?.data?.regime} />
      <div style={{ padding: '16px' }}>
        <BulletinCard latest={latest?.data} data={bulletin.data} loading={bulletin.loading} error={bulletin.error} onRetry={bulletin.reload} rateLimited={bulletin.rateLimited} retryAfter={bulletin.retryAfter} cachedAt={bulletin.cachedAt} />
      </div>
    </div>
  )
}
