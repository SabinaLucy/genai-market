import {useEffect,useState} from 'react'
import {fetchHeadlines} from '../../api'
function NewsPhoto({src}){const [failed,setFailed]=useState(false);return <div className={'vol-story-photo '+(!src||failed?'vol-story-photo-fallback':'')}>{src&&!failed&&<img src={src} alt="" loading="lazy" onError={()=>setFailed(true)}/>}</div>}
const categories=['All','Markets','Economy','Policy','Tech']
const rules=[
 ['Policy',/\b(federal reserve|fed|central banks?|interest rates?|monetary policy|fiscal policy|tariffs?|regulation|government policy|rate cuts?|rate hikes?)\b/i],
 ['Economy',/\b(economy|economic|inflation|gdp|recession|employment|unemployment|jobs report|consumer spending|retail sales|economic growth)\b/i],
 ['Tech',/\b(tech|technology|artificial intelligence|ai|semiconductors?|chips?|software|cybersecurity|cloud computing|nvidia|oracle|microsoft|apple|alphabet|openai)\b/i],
 ['Markets',/\b(markets?|stocks?|equities|shares|trading|volatility|vix|earnings|indices|index|wall street|bonds?|investors?|futures)\b/i]
]
// Decode feed markup as text only; never insert feed HTML into the live DOM.
function cleanText(value){
 const raw=String(value||'').replace(/<[^>]*>/g,' ')
 const decoded=raw.replace(/&(?:amp|lt|gt|quot|apos|nbsp|#\d+|#x[0-9a-f]+);/gi,entity=>{
  const named={'&amp;':'&','&lt;':'<','&gt;':'>','&quot;':'"','&apos;':"'",'&nbsp;':' '}
  if(named[entity.toLowerCase()]!==undefined)return named[entity.toLowerCase()]
  const hex=entity.toLowerCase().startsWith('&#x')
  const n=parseInt(entity.slice(hex?3:2,-1),hex?16:10)
  return Number.isInteger(n)&&n>0&&n<=0x10ffff?String.fromCodePoint(n):' '
 })
 return decoded.replace(/<[^>]*>/g,' ').replace(/\s+/g,' ').trim()
}
function classify(h){
 const metadata=String([h.category,h.section].filter(Boolean).join(' '))
 const title=cleanText(h.title||h.headline)
 const description=cleanText(h.description)
 const explicit=rules.find(([,pattern])=>pattern.test(metadata))
 if(/\b(stock market|market futures|dow|s&p 500|nasdaq futures|wall street)\b/i.test(title))return 'Markets'
 if(explicit)return explicit[0]
 return rules.find(([,pattern])=>pattern.test(title))?.[0]||rules.find(([,pattern])=>pattern.test(description))?.[0]||'Other'
}
const categoryNames={Markets:'market',Economy:'economic',Policy:'policy',Tech:'technology'}

export default function MarketNews(){
 const [items,setItems]=useState([]),[loading,setLoading]=useState(true),[error,setError]=useState(false),[filter,setFilter]=useState('All'),[more,setMore]=useState(false)
 useEffect(()=>{let active=true;fetchHeadlines().then(r=>{if(active)setItems(Array.isArray(r.data?.headlines)?r.data.headlines:[])}).catch(()=>{if(active)setError(true)}).finally(()=>{if(active)setLoading(false)});return()=>{active=false}},[])
 const filtered=items.filter(h=>filter==='All'||classify(h)===filter).slice(0,more?12:4)
 return <section className="vol-news"><div className="vol-news-head"><div className="vol-news-title"><span className="vol-news-icon">▣</span><div><h2>Market News</h2><p>Latest financial headlines and market developments</p></div></div><div className="vol-news-actions"><div className="vol-pills">{categories.map(c=><button key={c} className={filter===c?'active':''} aria-pressed={filter===c} onClick={()=>{setFilter(c);setMore(false)}}>{c}</button>)}</div><button className="vol-more" onClick={()=>setMore(v=>!v)}>{more?'Show Less':'View More'} ↗</button></div></div>
 {loading?<p className="vol-news-message">Loading the latest headlines…</p>:error?<div className="vol-news-message"><h3>News temporarily unavailable</h3><p>We’re unable to retrieve the latest headlines right now. Please check back shortly.</p></div>:filtered.length===0?<div className="vol-news-message" role="status" style={{display:'flex',flexDirection:'column',alignItems:'center',gap:12,textAlign:'center',padding:'32px 16px'}}><span aria-hidden="true" style={{fontSize:30,color:'#a78bfa'}}>▤</span><h3>{filter==='All'?'No headlines available right now':'You’re all caught up!'}</h3><p>{filter==='All'?'Please check back shortly for the latest financial developments.':`There are no ${categoryNames[filter]} headlines in the current news feed. Explore other categories for the latest financial developments.`}</p>{filter!=='All'&&<button type="button" className="vol-explore-news" onClick={()=>{setFilter('All');setMore(false)}}>Explore All News <span aria-hidden="true">→</span></button>}</div>:<div className="vol-news-grid">{filtered.map((h,i)=>{const src=h.image_url||h.image||h.urlToImage||h.thumbnail;const rawUrl=h.url||h.link;const url=typeof rawUrl==='string'&&/^https?:\/\//i.test(rawUrl)?rawUrl:null;return <a key={url||i} className={'vol-story '+(i===0?'featured':'')} href={url||'#'} onClick={e=>{if(!url)e.preventDefault()}} target="_blank" rel="noopener noreferrer"><NewsPhoto src={src}/><div className="vol-story-content"><span className="vol-story-category">{classify(h)==='Other'?'Financial News':classify(h)}</span><h3>{cleanText(h.title||h.headline)||'Market update'}</h3>{i===0&&cleanText(h.description)&&<p>{cleanText(h.description)}</p>}<div className="vol-story-meta"><span>{h.source||h.publisher||'Market news'}</span><span>{h.publishedAt&&!Number.isNaN(Date.parse(h.publishedAt))?new Date(h.publishedAt).toLocaleDateString():''} ↗</span></div></div></a>})}</div>}</section>
}