export const API_BASE = import.meta.env?.VITE_API_BASE || globalThis.location?.origin || "http://127.0.0.1:8000";

export function getLiveFrameUrl(jobId, sequence) {
  return `${API_BASE}/api/analyze/${jobId}/frame?seq=${sequence}`;
}

async function readResponse(response) {
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.detail || "Không thể kết nối với máy chủ phân tích.");
  }
  return data;
}

export async function startAnalysis(video, camera, mode, signal, clientId, clientSequence, buffered = false) {
  const health=await getHealth(signal);
  if(health.analysis_queue_protocol!==1)throw new Error('Backend đang chạy bản cũ, chưa hỗ trợ hủy tác vụ khi đổi video. Hãy khởi động lại backend rồi phân tích lại.');
  const body = new FormData();
  body.append("video", video);
  const params=new URLSearchParams({camera,mode});
  if(buffered)params.set('buffered','true');
  if(clientId){params.set('client_id',clientId);params.set('client_sequence',String(clientSequence));}
  const response = await fetch(`${API_BASE}/api/analyze?${params}`, {
    method: "POST",
    body,signal,
  });
  return readResponse(response);
}

export async function getAnalysis(jobId, since = 0, eventsSince = 0, signal) {
  const response = await fetch(`${API_BASE}/api/analyze/${jobId}?since=${since}&events_since=${eventsSince}`, {signal});
  return readResponse(response);
}

export async function reviewBounce(jobId,review) {
  return readResponse(await fetch(`${API_BASE}/api/analyze/${jobId}/bounce-review`,{
    method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(review),
  }));
}


export async function cancelAnalysis(jobId) {
  return readResponse(await fetch(`${API_BASE}/api/analyze/${jobId}`,{method:'DELETE',keepalive:true}));
}

export async function getHealth(signal) {
  const response = await fetch(`${API_BASE}/api/health`,{signal});
  return readResponse(response);
}
