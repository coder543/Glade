#include <os/signpost.h>

static os_log_t moss_log;
static os_signpost_id_t moss_interval;

void moss_prediction_begin(void) {
    if (!moss_log) moss_log = os_log_create("Glade", "MOSS");
    moss_interval = os_signpost_id_generate(moss_log);
    os_signpost_interval_begin(moss_log, moss_interval, "MOSS language");
}

void moss_prediction_end(void) {
    os_signpost_interval_end(moss_log, moss_interval, "MOSS language");
}
