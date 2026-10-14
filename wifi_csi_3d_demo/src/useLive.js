import {useEffect,useState} from 'react';
const offline={state:'OFFLINE',display_state:'MẤT TÍN HIỆU',node_status:'OFFLINE',stable_state:null,confidence:null,p_empty:null,p_occupied:null,packet_count_384:0,packet_rate:0};
export default function useLive(){
 const [data,setData]=useState(offline);
 useEffect(()=>{
  let ws,timer,closed=false,last=0;
  const connect=()=>{
   if(closed)return;
   const endpoint=new URL('/ws',window.location.href);
   endpoint.protocol=window.location.protocol==='https:'?'wss:':'ws:';
   ws=new WebSocket(endpoint.href);
   ws.onmessage=e=>{try{const d=JSON.parse(e.data);if(d.app!=='wifi-csi-node1-live')return;last=Date.now();setData(d)}catch{setData(offline)}};
   ws.onclose=()=>{setData(offline);if(!closed)timer=setTimeout(connect,1000)};
   ws.onerror=()=>ws.close();
  };
  connect();
  const stale=setInterval(()=>{if(Date.now()-last>=6000)setData(offline)},100);
  return()=>{closed=true;clearTimeout(timer);clearInterval(stale);if(ws)ws.close()};
 },[]);
 return data;
}