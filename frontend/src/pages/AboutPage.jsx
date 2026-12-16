import { useContext } from 'react'
import { ThemeContext } from '../ThemeContext'
import PageHeader from '../components/PageHeader'
import useIsMobile from '../useIsMobile'

const pipeline = [
 ['Financial Data','Market observations and economic indicators'],
 ['Machine Learning','Volatility forecasting and predictive modeling'],
 ['Risk Intelligence','Market regimes and uncertainty estimation'],
 ['Explainable AI','Understanding the factors behind predictions'],
 ['Agentic AI','Reasoning, analysis and contextual assistance'],
 ['Interactive Platform','Accessible financial intelligence'],
]
const methods = [
 ['Volatility Forecasting','Machine learning models estimate future VIX values over 1, 5 and 10 trading days, helping users explore potential changes in market volatility.'],
 ['Uncertainty Quantification','Conformal prediction provides prediction intervals that communicate uncertainty rather than presenting forecasts as guaranteed outcomes.'],
 ['Market Regime Classification','Market conditions are categorized into three stress regimes: LOW, ELEVATED and CRISIS, providing a clearer understanding of financial market conditions.'],
 ['Explainable AI','SHAP helps identify the factors influencing model predictions, making machine learning outputs more transparent and interpretable.'],
 ['Historical Analysis and Backtesting','Historical market patterns, comparable events and strategy evaluations provide context for understanding current market conditions.'],
 ['Agentic AI','Ask Volarix combines conversational intelligence with specialized analytical capabilities to answer questions, interpret financial data and explain market behavior.'],
]
const pages = [
 ['Overview','Market conditions, volatility forecasts and key financial indicators.'],
 ['AI Intelligence','AI generated market reports, financial news and uncertainty analysis.'],
 ['Regime Analysis','Market stress classification, risk drivers and strategy evaluation.'],
 ['Ask Volarix','Interactive AI assistance for financial analysis and general questions.'],
 ['Market Explorer','Historical trends, stress calendars, period comparisons and historical patterns.'],
 ['My Workspace','Personalized market monitoring, saved snapshots and local threshold alerts.'],
]
const links = [
 ['GitHub','https://github.com/SabinaLucy/genai-market','Source code and notebooks'],
 ['API Documentation','https://sabinalucy-volarix.hf.space/docs','FastAPI endpoints'],
 ['Hugging Face','https://huggingface.co/spaces/SabinaLucy/volarix','Backend hosting'],
]
export default function AboutPage(){
 const mobile=useIsMobile()
 const dark=useContext(ThemeContext)
 const purple=dark?'#c4b5fd':'#5b21b6'
 const line=dark?'linear-gradient(90deg,transparent,rgba(167,139,250,0.7),transparent)':'linear-gradient(90deg,transparent,rgba(91,33,182,0.8),transparent)'
 const border=dark?'rgba(167,139,250,0.2)':'rgba(91,33,182,0.3)'
 const tint=dark?'rgba(167,139,250,0.06)':'rgba(91,33,182,0.07)'
 const p={fontSize:mobile?14:15,lineHeight:1.85,color:'var(--text-1)',margin:'0 0 12px'}
 const h={fontSize:mobile?19:23,color:purple,fontWeight:700,letterSpacing:'-.025em',margin:'0 0 14px'}
 const divider=<div aria-hidden="true" style={{height:1,background:line,margin:mobile?'28px 0':'40px 0'}}/>
 const glass={border:'1px solid '+border,borderRadius:18,background:dark?'linear-gradient(145deg,rgba(167,139,250,.13),rgba(167,139,250,.025))':'linear-gradient(145deg,rgba(255,255,255,.8),rgba(91,33,182,.06))'}
 return <div className="vol-about-final fade-up">
 <style>{`
 .vol-about-final *{box-sizing:border-box}
 .vol-about-final .about-monolith{animation:aboutFloat 5s ease-in-out infinite;transform-origin:center;transform-box:fill-box}
 .vol-about-final .about-beam{background-size:200% 100%;animation:aboutFlow 3s linear infinite}
 .vol-about-final a:focus-visible{outline:2px solid currentColor;outline-offset:4px}
 @keyframes aboutFloat{50%{transform:translateY(-7px)}}
 @keyframes aboutFlow{to{background-position:200% 0}}
 @media(prefers-reduced-motion:reduce){.vol-about-final .about-monolith,.vol-about-final .about-beam{animation:none}}
 `}</style>
 <PageHeader title="About Volarix" subtitle="The intelligence behind the platform" page="about"/>
 <main style={{maxWidth:800,margin:'0 auto',padding:mobile?'24px 16px 40px':'44px 32px 64px'}}>
 <section style={{textAlign:'center',padding:'8px 0 12px'}}>
 <svg viewBox="0 0 320 180" style={{width:'100%',maxWidth:390,display:'block',margin:'0 auto'}} aria-hidden="true">
 <defs><linearGradient id="aboutSlab" x1="0" y1="0" x2="1" y2="1"><stop stopColor={dark?'#51406e':'#f8f5ff'}/><stop offset="1" stopColor={dark?'#181226':'#c4b5fd'}/></linearGradient><linearGradient id="aboutMetal" x1="0" y1="0" x2="1" y2="1"><stop stopColor={dark?'#f5efff':'#a78bfa'}/><stop offset="1" stopColor="#5b21b6"/></linearGradient><radialGradient id="aboutHalo"><stop stopColor="#a78bfa" stopOpacity=".28"/><stop offset="1" stopColor="#a78bfa" stopOpacity="0"/></radialGradient></defs>
 <ellipse cx="160" cy="90" rx="150" ry="85" fill="url(#aboutHalo)"/><ellipse cx="160" cy="165" rx="62" ry="6" fill="#a78bfa" opacity=".2"/>
 <g className="about-monolith"><path d="M116 23L190 12L207 27V145L132 157L116 141Z" fill={dark?'#302443':'#b8a5e8'} stroke={purple} strokeOpacity=".5"/><path d="M116 23L190 12V145L116 157Z" fill="url(#aboutSlab)" stroke={purple} strokeOpacity=".45"/><path d="M128 53L141 51L154 87L167 47L180 45L160 108L148 110Z" fill="url(#aboutMetal)"/></g>
 </svg>
 <div style={{color:purple,letterSpacing:'.28em',fontSize:12,fontWeight:700}}>VOLARIX</div>
 <h1 style={{fontSize:mobile?32:48,letterSpacing:'-.045em',lineHeight:1.12,margin:'12px 0',color:'var(--text-1)'}}>Intelligence in uncertainty.</h1>
 <p style={{...p,color:purple,fontWeight:600}}>AI powered financial market stress intelligence.</p>
 <p style={p}>Transforming complex financial data into meaningful, accessible and explainable insights.</p>
 </section>
 {divider}
 <section><h2 style={h}>01. What is Volarix?</h2>
 <p style={p}>Volarix is an intelligent financial market stress analysis platform designed to help users understand market volatility, anticipate potential changes and explore the factors influencing financial risk.</p>
 <p style={p}>By combining machine learning, financial data, explainable AI and agentic intelligence, Volarix makes complex market information accessible to both technical and nontechnical users.</p>
 <div style={{display:'grid',gridTemplateColumns:'repeat(3,minmax(0,1fr))',gap:8,textAlign:'center',marginTop:24}}>{[['1 · 5 · 10','Trading day forecasts'],['3','Market regimes'],['AI','Agentic intelligence']].map(([n,t])=><div key={t}><strong style={{color:purple,fontSize:mobile?22:32}}>{n}</strong><div style={{fontSize:12,color:'var(--text-2)',marginTop:5}}>{t}</div></div>)}</div></section>
 {divider}
 <section><h2 style={h}>02. How does Volarix work?</h2><p style={p}>Volarix brings together multiple layers of financial intelligence, transforming market observations into forecasts, risk assessments and understandable explanations.</p>
 <div style={{display:'grid',justifyItems:'center',marginTop:22}}>{pipeline.map(([t,s],i)=><div key={t} style={{display:'contents'}}>{i>0&&<div className="about-beam" style={{height:22,width:2,background:'linear-gradient(180deg,#5b21b6,#a78bfa,#5b21b6)'}}/>}<div style={{width:'100%',maxWidth:480,border:'1px solid '+border,borderRadius:12,padding:'13px 16px',display:'flex',alignItems:'center',gap:14}}><span style={{color:purple,fontSize:13,fontWeight:700}}>{String(i+1).padStart(2,'0')}</span><div><strong style={{color:purple,fontSize:15}}>{t}</strong><div style={{color:'var(--text-2)',fontSize:13,marginTop:4,lineHeight:1.5}}>{s}</div></div></div></div>)}</div></section>
 {divider}
 <section><h2 style={h}>03. The science behind the intelligence</h2>{methods.map(([t,s])=><div key={t} style={{marginBottom:20}}><h3 style={{color:purple,fontSize:15,margin:'0 0 5px'}}>{t}</h3><p style={p}>{s}</p></div>)}</section>
 {divider}
 <section><h2 style={h}>04. Explore the platform</h2>{pages.map(([t,s])=><div key={t} style={{display:'flex',gap:12,alignItems:'baseline',marginBottom:15}}><span aria-hidden="true" style={{color:purple}}>◆</span><div><strong style={{color:purple,fontSize:15}}>{t}</strong><p style={{...p,margin:'3px 0 0'}}>{s}</p></div></div>)}</section>
 {divider}
 <section><h2 style={h}>05. Technology and architecture</h2><p style={p}>Volarix demonstrates the integration of artificial intelligence, machine learning, data science and full stack software engineering within a unified financial intelligence system.</p><div style={{display:'flex',flexWrap:'wrap',gap:8,margin:'18px 0'}}>{['Python','FastAPI','PyTorch','Scikit-learn','XGBoost','SHAP','Conformal Prediction','Agentic AI','React','Recharts','Vercel','Hugging Face'].map(t=><span key={t} style={{border:'1px solid '+border,background:tint,color:purple,borderRadius:8,padding:'6px 10px',fontSize:12}}>{t}</span>)}</div><p style={{...p,fontSize:13}}>The technology stack includes research and production components; not every model is used for live forecasting.</p><div style={{display:'grid',gridTemplateColumns:mobile?'1fr':'repeat(3,minmax(0,1fr))',gap:10}}>{links.map(([t,url,s])=><a key={t} href={url} target="_blank" rel="noopener noreferrer" style={{border:'1px solid '+border,background:tint,borderRadius:12,padding:14,color:purple,textDecoration:'none'}}><strong style={{fontSize:13}}>{t} ↗</strong><div style={{fontSize:11,color:'var(--text-2)',marginTop:5}}>{s}</div></a>)}</div></section>
 {divider}
 <section><h2 style={h}>06. The creator</h2><div style={{...glass,padding:mobile?19:28}}><div style={{display:'flex',alignItems:'center',gap:15,marginBottom:20}}><div style={{width:60,height:60,flexShrink:0,display:'grid',placeItems:'center',borderRadius:15,background:'linear-gradient(145deg,#c4b5fd,#5b21b6)',color:'#fff',fontSize:23,fontWeight:800}}>SB</div><div><h3 style={{fontSize:23,color:'var(--text-1)',margin:0}}>Sabina Bimbi</h3><div style={{color:purple,fontSize:14,marginTop:5}}>AI/ML Engineer & Data Scientist</div><div style={{color:'var(--text-2)',fontSize:12,marginTop:5}}>Michigan Technological University</div></div></div>
 <div style={{...p,fontWeight:500}}>PhD in Computational Sciences & Engineering<br/>M.S. Data Science<br/>BSc IT, specializing in Software Engineering</div>
 <p style={p}>Volarix was independently designed and developed by Sabina Bimbi as a professional portfolio project demonstrating the practical application of artificial intelligence, machine learning, data science, agentic systems and full stack software engineering.</p><p style={p}>The project reflects her interest in building intelligent, explainable and accessible systems that transform complex data into meaningful insights.</p><div style={{display:'flex',flexWrap:'wrap',gap:20}}><a style={{color:purple,fontWeight:700,fontSize:14}} href="https://sabinabimbi.dev" target="_blank" rel="noopener noreferrer">Personal Portfolio ↗</a><a style={{color:purple,fontWeight:700,fontSize:14}} href="https://github.com/SabinaLucy" target="_blank" rel="noopener noreferrer">GitHub ↗</a></div></div></section>
 {divider}
 <section><h2 style={h}>07. Research and responsible use</h2><p style={p}>Volarix is an independent educational, research and professional portfolio project. It is not a commercial investment advisory service.</p><p style={p}>Forecasts and analyses are generated using statistical models and artificial intelligence. Market data may be delayed, predictions contain uncertainty, and historical performance does not guarantee future results.</p><p style={p}>All information is provided for educational and informational purposes and should not be interpreted as investment advice.</p></section>
 {divider}
 <footer style={{textAlign:'center',padding:'8px 0'}}><h2 style={{...h,fontStyle:'italic'}}>Built for insight. Not certainty.</h2><p style={{...p,fontSize:13,color:'var(--text-2)'}}>Designed and developed by Sabina Bimbi.</p></footer>
 </main></div>
}
