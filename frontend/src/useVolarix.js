import { useState, useEffect, useCallback, useRef } from 'react'
import {
  fetchLatest, fetchPredict, fetchAnalogues,
  fetchShap, fetchBacktest, fetchBulletin, fetchVixHistory,
} from './api'

function friendlyError(e) {
 const status=e?.response?.status
 if(status===429)return 'Request limit reached. Please try again later.'
 if(status===402||status===503||status===502||status===504)return 'Volarix is temporarily unavailable. Please try again shortly.'
 if(e?.code==='ECONNABORTED')return 'This request took longer than expected. Please try again.'
 return e?.response?'Information temporarily unavailable. Please try again later.':'Could not connect. Please check your connection and try again.'
}
const POLL_INTERVAL = 60_000

function useEndpoint(fetcher, deps = []) {
  const [data,    setData]    = useState(null)
  const [loading, setLoading] = useState(true)
  const [error,   setError]   = useState(null)

  const pending=useRef(false)
  const [updatedAt,setUpdatedAt]=useState(null)
  const load = useCallback(async () => {
    if(pending.current)return
    pending.current=true
    try {
      setError(null)
      const res = await fetcher()
      setData(res.data)
      setUpdatedAt(new Date())
    } catch (e) {
      setError(friendlyError(e))
    } finally {
      pending.current=false
      setLoading(false)
    }
  }, deps) // eslint-disable-line

  return { data, loading, error, reload: load, updatedAt }
}

const BULLETIN_CACHE_KEY = 'volarix-bulletin-last-success-v1'
const BULLETIN_RETRY_KEY = 'volarix-bulletin-retry-after-v1'
const BULLETIN_COOLDOWN_MS = 60 * 60 * 1000

function readStored(key) {
  try { return JSON.parse(localStorage.getItem(key) || 'null') } catch { return null }
}

function useCachedBulletin(referenceDate, enabled) {
  const pending=useRef(false)
  const attempted=useRef(null)
  const [cached, setCached] = useState(() => readStored(BULLETIN_CACHE_KEY))
  const [data, setData] = useState(() => readStored(BULLETIN_CACHE_KEY)?.data || null)
  const [loading, setLoading] = useState(!readStored(BULLETIN_CACHE_KEY)?.data)
  const [error, setError] = useState(null)
  const [rateLimited, setRateLimited] = useState(false)
  const [retryAfter, setRetryAfter] = useState(() => Number(readStored(BULLETIN_RETRY_KEY)) || 0)

  const reload = useCallback(async () => {
    const blockedUntil = Number(readStored(BULLETIN_RETRY_KEY)) || 0
    if (Date.now() < blockedUntil) {
      setRateLimited(true)
      setRetryAfter(blockedUntil)
      setLoading(false)
      return
    }
    if(pending.current)return
    pending.current=true
    setLoading(!data)
    setError(null)
    try {
      const res = await fetchBulletin()
      setData(res.data)
      const entry = { data: res.data, savedAt: Date.now() }
      setCached(entry)
      try { localStorage.setItem(BULLETIN_CACHE_KEY, JSON.stringify(entry)) } catch { /* storage unavailable */ }
      try { localStorage.removeItem(BULLETIN_RETRY_KEY) } catch { /* storage unavailable */ }
      setRateLimited(false)
      setRetryAfter(0)
    } catch (e) {
      if (e?.response?.status === 429) {
        const retryHeader = e.response?.headers?.['retry-after']
        const parsedSeconds = Number(retryHeader)
        const parsedDate = Date.parse(retryHeader)
        const delay = retryHeader && Number.isFinite(parsedSeconds) ? Math.max(0,parsedSeconds * 1000) : Number.isFinite(parsedDate) ? Math.max(0,parsedDate - Date.now()) : BULLETIN_COOLDOWN_MS
        const until = Date.now() + delay
        setRetryAfter(until)
        setRateLimited(true)
        try { localStorage.setItem(BULLETIN_RETRY_KEY, String(until)) } catch { /* storage unavailable */ }
        setError('AI report request limit reached.')
      } else {
        setError(friendlyError(e))
      }
    } finally { pending.current=false; setLoading(false) }
  }, [data])

  useEffect(()=>{
    if(!enabled||!referenceDate)return
    if(cached?.data?.date===referenceDate||attempted.current===referenceDate)return
    attempted.current=referenceDate
    reload()
  },[enabled,referenceDate])
  return { data, loading, error, reload, rateLimited, retryAfter, cachedAt: cached?.savedAt || null }
}

export default function useVolarix(page) {
  const [horizon,     setHorizon]     = useState(5)
  const [lastTick,    setLastTick]    = useState(Date.now())
  const [prevRegime,  setPrevRegime]  = useState(null)
  const [regimeAlert, setRegimeAlert] = useState(null)


  const latest    = useEndpoint(() => fetchLatest(),         [lastTick])
  const referenceDate=latest.data?.csv_date
  const f1=useEndpoint(()=>fetchPredict(1),[])
  const f5=useEndpoint(()=>fetchPredict(5),[])
  const f10=useEndpoint(()=>fetchPredict(10),[])
  const selected={1:f1,5:f5,10:f10}[horizon]
  const predict={...selected,forecasts:{1:f1.data,5:f5.data,10:f10.data},fetching:f1.loading||f5.loading||f10.loading}
  useEffect(()=>{if(referenceDate){f1.reload();f5.reload();f10.reload()}},[referenceDate])
  const history = useEndpoint(()=>fetchVixHistory('30D'),[])
  useEffect(()=>{if(referenceDate)history.reload()},[referenceDate])
  const analogues = useEndpoint(() => fetchAnalogues(),      [])
  const shap      = useEndpoint(() => fetchShap(),           [])
  const backtest  = useEndpoint(() => fetchBacktest(),       [])
  const bulletin  = useCachedBulletin(referenceDate, page==='bulletin'||page==='workspace')

  useEffect(() => { latest.reload()    }, [lastTick])
  useEffect(() => { analogues.reload() }, [])
  useEffect(() => { shap.reload()      }, [])
  useEffect(() => { backtest.reload()  }, [])

  useEffect(() => {
    const id = setInterval(() => setLastTick(Date.now()), POLL_INTERVAL)
    return () => clearInterval(id)
  }, [])

  useEffect(() => {
    if (!latest.data) return
    const regime = latest.data.regime
    if (prevRegime && prevRegime !== regime) {
      setRegimeAlert({ from: prevRegime, to: regime, ts: Date.now() })
    }
    setPrevRegime(regime)
  }, [latest.data?.regime])


  const refresh = () => {
  setLastTick(Date.now())
  f1.reload();f5.reload();f10.reload()
}

 return {
  latest, predict, analogues, shap, backtest, bulletin, history,
  horizon, setHorizon, refresh,
  lastUpdated:latest.updatedAt, regimeAlert, setRegimeAlert,
 }
}
