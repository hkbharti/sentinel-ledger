package com.sentinelledger.web;

import com.sentinelledger.model.ApiModels.DriftReportResponse;
import com.sentinelledger.model.ApiModels.MonitoringSummaryResponse;
import com.sentinelledger.service.FraudTriageService;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("/api/v1/monitoring")
public class MonitoringController {

    private final FraudTriageService triageService;

    public MonitoringController(FraudTriageService triageService) {
        this.triageService = triageService;
    }

    @GetMapping("/summary")
    public MonitoringSummaryResponse summary() {
        return triageService.getMonitoringSummary();
    }

    @GetMapping("/drift")
    public DriftReportResponse drift(@RequestParam(defaultValue = "false") boolean simulate) {
        return triageService.checkDrift(simulate);
    }
}
