// The photo with the detected lesion outline drawn over it. The box takes the photo's own
// aspect ratio so the outline (normalised 0..1 coordinates) lines up exactly.
export default function LesionView({ src, contour, diameter, alt = 'Lesion photo', children }) {
  const d = contour?.length ? 'M' + contour.map(([x, y]) => `${x} ${y}`).join(' L') + ' Z' : null
  return (
    <div className="lesion">
      {src && <img src={src} alt={alt} />}
      {d && (
        <svg className="contour" viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden="true">
          <path d={d} />
        </svg>
      )}
      <span className="corner tl" /><span className="corner tr" /><span className="corner bl" /><span className="corner br" />
      {diameter ? <span className="size-tag">{Number(diameter).toFixed(1)} mm</span> : null}
      {children}
    </div>
  )
}
