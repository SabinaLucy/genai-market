import {useState} from 'react'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'
import rehypeKatex from 'rehype-katex'
import {Prism as SyntaxHighlighter} from 'react-syntax-highlighter'
import {vscDarkPlus} from 'react-syntax-highlighter/dist/esm/styles/prism'
import 'katex/dist/katex.min.css'
import './assistant-response.css'
const pages={overview:'overview',regime:'regime','regime-analysis':'regime',bulletin:'bulletin','ai-intelligence':'bulletin','market-explorer':'market',market:'market',ask:'ask','ask-volarix':'ask',workspace:'workspace','my-workspace':'workspace',backtest:'backtest',backtesting:'backtest',about:'about'}
function Code({children}){
 const [status,setStatus]=useState('Copy')
 const code=children?.props
 const value=String(code?.children??'').replace(/\n$/,'')
 const language=code?.className?.replace('language-','')||'text'
 return <div className="va-code"><div className="va-code-head"><span>{language}</span><button type="button" onClick={async()=>{try{await navigator.clipboard.writeText(value);setStatus('Copied')}catch{setStatus('Copy unavailable')}}}>{status}</button></div><SyntaxHighlighter language={language} style={vscDarkPlus} customStyle={{margin:0}}>{value}</SyntaxHighlighter></div>
}
export default function AssistantResponse({text,onNav}){
 return <div className="va-response"><Markdown skipHtml remarkPlugins={[remarkGfm,remarkMath]} rehypePlugins={[rehypeKatex]} components={{
 a:({href,children})=>{const page=pages[(href||'').replace(/^[/#]+/,'')];return page&&onNav?<a href={href} onClick={e=>{e.preventDefault();onNav(page)}}>{children}</a>:/^https?:\/\//i.test(href||'')?<a href={href} target="_blank" rel="noopener noreferrer">{children}</a>:<span>{children}</span>},
 img:({alt})=><span>{alt||'Image'}</span>,
 pre:({children})=><Code>{children}</Code>,
 table:({children})=><div className="va-table"><table>{children}</table></div>
 }}>{String(text??'').replace(/\\\((.*?)\\\)/gs,(_,v)=>'$'+v+'$').replace(/\\\[(.*?)\\\]/gs,(_,v)=>'$$'+v+'$$')}</Markdown></div>
}
export function assistantError(e){
 const s=e?.response?.status||e?.status
 if(s===429)return 'You’ve reached the hourly AI request limit. Your conversation is preserved. Please try again later.'
 if(s===413)return 'This attachment is too large. Please choose a smaller file.'
 if(s===400||s===422||s===415)return 'We could not process this request. Please check your question or attachment.'
 if(s>=500||s===402)return 'AI analysis is temporarily unavailable. Please try again later.'
 return 'Unable to get a response right now. Please check your connection and try again.'
}
