"""WebSocket transport for the merged Realtime-Venus-Omni-1.5 duplex API."""
import base64
from hashlib import sha256
from pathlib import Path
from tokenizers import Tokenizer
from .load import load
from .tool_events import ToolEvents


class Runtime:
    def __init__(self):
        self.model, self.voice, self.ids, self.duplex = load()
        self.prompt = "Streaming Omni Conversation.\nStreaming unit duration: 500 ms."
        self.tokenizer_path = Path(self.model.local_root()) / "tokenizer.json"
        self.tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        self.digest = sha256(self.prompt.encode("utf-8")).hexdigest()
        self.key = None
        self.session = None
        # Initialize the native vocoder and verify the exact reference before serving.
        self.begin(False, self.prompt, lambda _: None)
        self.finish(True)
        print("Merged HT ready",flush=True)

    def begin(self, video, prompt, emit):
        # Bind the frozen per-conversation registry. A profile update only applies
        # on the next prepare, never in the middle of a Thinker/Talker session.
        self.prompt = prompt
        self.digest = sha256(prompt.encode("utf-8")).hexdigest()
        self.emit = emit
        self.key = None
        self.session = self.model.prepare(
            mode="pa", system_prompt=prompt, event_log=ToolEvents(emit),
            ref_tokens=self.ids, ref_audio=self.voice, ref_wav=self.voice, seed=0,
            max_tail_tokens=256,
        )
        s=self.session
        if s.talker.ref_tokens != self.ids or s.args.ref_wav != self.voice:
            raise RuntimeError("Incorrect speaker conditioning")
        # Keep the native PA audio prefix, tool protocol and sampling.
        # prepare() resets the policy, so apply both overrides on every new session.
        engine=s.engine
        d=engine.duplex
        d.force_listen_count=6
        d.max_new_speak_tokens_per_chunk=engine.limit=128
        if (not engine.delegate or engine.decode!="sampling" or engine.voice!=self.voice
                or d.delegate_start_id<0 or d.delegate_start_id in d.decoder.forbidden_token_ids):
            raise RuntimeError("PA speech/delegate configuration mismatch")
        print("PA",self.digest,"decode",engine.decode,"force_listen",d.force_listen_count,
              "limit",engine.limit,"delegate_allowed",True,"ref_audio",engine.voice.name)
        print("Started", "omni" if video else "audio", s.args.ref_wav.name,
              len(s.talker.ref_tokens), s.args.tokens_per_chunk,s.args.vocoder_chunk_size)

    def think(self, wave, frame, feedback, reply_to=None):
        self.model.streaming_prefill(audio=wave,frame=frame,text=feedback,reply_to=reply_to)
        chunk=self.model.streaming_generate()
        return dict(chunk.result, raw_text=chunk.raw_text, native=chunk)

    def audio(self, pcm):
        if pcm is None or not len(pcm):
            return 0
        if self.key is None or pcm.ndim != 1 or pcm.dtype.name!="int16":
            raise RuntimeError("Unexpected audio data")
        data=base64.b64encode(pcm.astype("<i2",copy=False).tobytes()).decode("ascii")
        self.emit(dict(type="playback",utterance_id=self.key, chunk_index=self.index,
                       chunk_seq=self.index+1,data=data,sample_rate=24000,channels=1,
                       format="pcm_s16le",decode_mode="streaming"))
        self.index+=1
        return len(pcm)

    def end(self,reason):
        if self.key is None:
            return
        abort=reason=="interrupt"
        if abort:
            self.emit(dict(type="playback_abort",utterance_id=self.key))
        self.emit(dict(type="response_end",utterance_id=self.key,interrupted=abort,
                       reason=reason,status="cancelled" if abort else "completed"))
        if not abort:
            self.emit(dict(type="playback_end",utterance_id=self.key))
        self.key=None

    def speak(self,result,index,public):
        s=self.session
        chunk=result["native"]
        reason=chunk.extra["closed_by"]
        rows=s.state["chunk_details"]
        if chunk.sample_rate!=24000:
            raise ValueError("Unexpected sample rate")
        n=0
        for row in rows:
            ids=row["input_text_ids"]
            if not ids:
                continue
            if self.key is None:
                self.key="turn-"+str(row["turn"])
                self.index=0
                self.previous=""
            # Caption the exact public IDs used for synthesis, never raw control spans.
            value=s.hx.tokenizer.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            n+=len(ids)
            if value:
                joined=self.duplex.join_speech([self.previous,value])
                self.emit(dict(type="text",utterance_id=self.key,text=joined[len(self.previous):]))
                self.previous=value
        samples=0 if chunk.interrupt else self.audio(chunk.audio)
        if reason:
            self.end(reason)
        # These collections are for offline dump files only. Leave the model's
        # own incremental audio cursor, decoder and hidden-state cursor intact.
        rows.clear()
        s.state["pcm"].clear()
        s.state["turn_marks"].clear()
        return dict(delegate_starts=chunk.token_ids.count(s.engine.duplex.delegate_start_id),
                    validated_calls=len(chunk.calls),text_tokens=n,speech_tokens=len(chunk.speech_tokens),samples=samples,
                    reason=reason,active=self.key is not None)

    def finish(self,abort):
        if self.session is None:
            return
        try:
            if not abort:
                self.audio(self.model.finish_session())
                self.end("session_end")
        finally:
            self.model.reset_session()
            self.session=None
            self.key=None
            self.emit=None


