"""Bound request bodies, restrict cross-origin browser POSTs, add headers. Not authentication."""
from starlette.responses import JSONResponse
from urllib.parse import urlsplit
class SecurityMiddleware:
    def __init__(self,app,max_body=2_000_000): self.app=app; self.max_body=max_body
    async def __call__(self,scope,receive,send):
        if scope['type']!='http': return await self.app(scope,receive,send)
        headers=dict(scope['headers']); path=scope.get('path',''); method=scope['method']
        async def secure_send(message):
            if message['type']=='http.response.start':
                h=message.setdefault('headers',[]); h.extend([(b'x-content-type-options',b'nosniff'),(b'x-frame-options',b'DENY'),(b'referrer-policy',b'no-referrer'),(b'cache-control',b'no-store')]);
                if path not in ('/docs','/redoc'): h.append((b'content-security-policy',b"default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"))
            await send(message)
        async def reject(status,detail): await JSONResponse({'detail':detail},status_code=status)(scope,receive,secure_send)
        if method in ('POST','PUT','PATCH'):
            origin=headers.get(b'origin'); host=headers.get(b'host',b'').decode('latin1');
            if origin:
                try: parsed=urlsplit(origin.decode('latin1'))
                except ValueError: return await reject(403,'Invalid origin')
                if parsed.netloc!=host or parsed.scheme not in ('http','https'): return await reject(403,'Cross-origin write denied')
            if headers.get(b'content-type',b'').split(b';')[0].strip().lower()!=b'application/json': return await reject(415,'JSON required')
            chunks=[]; size=0
            while True:
                m=await receive()
                if m['type']=='http.disconnect': return
                chunk=m.get('body',b''); size+=len(chunk)
                if size>self.max_body: return await reject(413,'Request body too large')
                chunks.append(chunk)
                if not m.get('more_body',False): break
            delivered=False
            async def replay():
                nonlocal delivered
                if delivered: return await receive()
                delivered=True; return {'type':'http.request','body':b''.join(chunks),'more_body':False}
            return await self.app(scope,replay,secure_send)
        return await self.app(scope,receive,secure_send)
