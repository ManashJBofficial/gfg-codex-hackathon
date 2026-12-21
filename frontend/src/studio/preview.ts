import { sourcePath } from './data'
import type { Recording } from './data'

const DIRECT_CONTAINERS = new Set(['mp4', 'm4v', 'mov', 'webm'])
const EIGHT_BIT_PIXEL = new Set(['yuv420p', 'yuvj420p'])
const MP4_AUDIO = new Set(['aac', 'mp3'])
const WEBM_AUDIO = new Set(['opus', 'vorbis'])

function extension(source: Recording) {
  const basename = (source.filename || '').split(/[\\/]/).pop() || ''
  const dot = basename.lastIndexOf('.')
  return dot >= 0 ? basename.slice(dot + 1).toLowerCase() : ''
}

export function previewMode(source: Recording): 'direct' | 'hls' {
  const container = extension(source)
  if (!DIRECT_CONTAINERS.has(container)) return 'hls'
  const streams = source.streams ?? []
  const video = streams.find(stream => stream.codec_type === 'video' && stream.index === source.video_stream)
    ?? streams.find(stream => stream.codec_type === 'video' && !stream.disposition?.attached_pic)
  if (!video?.codec_name) return 'direct'
  const codec = video.codec_name.toLowerCase()
  const pixel = (video.pix_fmt ?? '').toLowerCase()
  const profile = (video.profile ?? '').toLowerCase()
  if ((pixel && !EIGHT_BIT_PIXEL.has(pixel)) || /10|422|444/.test(profile)) return 'hls'
  const audio = streams.filter(stream => stream.codec_type === 'audio')
  if (container === 'webm') {
    if (!['vp8', 'vp9', 'av1'].includes(codec)) return 'hls'
    return audio.every(stream => !stream.codec_name || WEBM_AUDIO.has(stream.codec_name.toLowerCase()))
      ? 'direct' : 'hls'
  }
  if (codec !== 'h264') return 'hls'
  return audio.every(stream => !stream.codec_name || MP4_AUDIO.has(stream.codec_name.toLowerCase()))
    ? 'direct' : 'hls'
}

export const previewPlaylistPath = (id: string) => '/api' + sourcePath(id) + '/preview/playlist.m3u8'
