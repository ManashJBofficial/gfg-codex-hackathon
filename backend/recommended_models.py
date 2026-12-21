from . import required_models, speech_models


def overview(settings, required_downloads=required_models.DOWNLOADS, speech_downloads=speech_models.DOWNLOADS):
    return dict(required=required_models.overview(settings, required_downloads),
                transcription=speech_models.overview(settings, speech_downloads),
                select_turbo=speech_models.recommended_activation(settings))


def start(settings, required_downloads=required_models.DOWNLOADS, speech_downloads=speech_models.DOWNLOADS):
    required_downloads.start(settings)
    speech_downloads.start(settings, speech_models.recommended(settings), speech_models.recommended_activation(settings))
    return overview(settings, required_downloads, speech_downloads)


def import_existing(settings, directory, speech_model, required_downloads=required_models.DOWNLOADS,
                    speech_downloads=speech_models.DOWNLOADS):
    required_downloads.start(settings, source=directory)
    if speech_model != "none":
        speech_downloads.start(settings, speech_model, activate=True, source=directory)
    return overview(settings, required_downloads, speech_downloads)
