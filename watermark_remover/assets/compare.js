// The before/after view. The hidden video has the source in its upper half and the result in
// its lower half, so both always show the same moment.
const canvas = element.querySelector("canvas");
const divider = element.querySelector(".divider-handle");
const position = element.querySelector(".position");
const button = element.querySelector(".toggle");
const picture = canvas.getContext("2d");
const source = () => document.querySelector("#compare-source video");
let seeking = false;

function draw() {
  if (!element.isConnected) return;
  requestAnimationFrame(draw);
  const video = source();
  element.classList.toggle("ready", Boolean(video && video.videoWidth));
  if (!video || !video.videoWidth || element.offsetParent === null) return;
  const width = video.videoWidth;
  const height = video.videoHeight / 2;
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const edge = Math.round((width * divider.value) / 100);
  picture.drawImage(video, 0, height, width, height, 0, 0, width, height);
  if (edge > 0) picture.drawImage(video, 0, 0, edge, height, 0, 0, edge, height);
  element.style.setProperty("--edge", `${divider.value}%`);
  if (!seeking && video.duration) position.value = (1000 * video.currentTime) / video.duration;
  const state = video.paused ? "Play" : "Pause";
  if (button.textContent !== state) button.textContent = state;
}

button.addEventListener("click", () => {
  const video = source();
  if (!video) return;
  video.muted = true;
  video.loop = true;
  if (video.paused) video.play();
  else video.pause();
});
position.addEventListener("input", () => {
  const video = source();
  seeking = true;
  if (video && video.duration) video.currentTime = (position.value / 1000) * video.duration;
});
position.addEventListener("change", () => { seeking = false; });
draw();
