package com.sentinelledger.web;

import com.sentinelledger.model.ApiModels.AlertDetailResponse;
import com.sentinelledger.model.ApiModels.DispositionRequest;
import com.sentinelledger.model.ApiModels.SarDraftResponse;
import com.sentinelledger.model.ApiModels.ScoreTransactionRequest;
import com.sentinelledger.model.ApiModels.TransactionSummary;
import com.sentinelledger.service.FraudTriageService;
import jakarta.validation.Valid;
import java.util.List;
import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.ResponseStatus;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.server.ResponseStatusException;

@RestController
@RequestMapping("/api/v1")
public class TransactionController {

    private final FraudTriageService triageService;

    public TransactionController(FraudTriageService triageService) {
        this.triageService = triageService;
    }

    @PostMapping("/transactions/score")
    @ResponseStatus(HttpStatus.CREATED)
    public TransactionSummary score(@Valid @RequestBody ScoreTransactionRequest request) {
        return triageService.scoreTransaction(request);
    }

    @PostMapping("/demo/simulate/{scenario}")
    @ResponseStatus(HttpStatus.CREATED)
    public TransactionSummary simulate(@PathVariable String scenario) {
        return triageService.simulateScenario(scenario);
    }

    @GetMapping("/transactions")
    public List<TransactionSummary> list(
            @RequestParam(defaultValue = "ALL") String decision,
            @RequestParam(defaultValue = "40") int limit
    ) {
        return triageService.listTransactions(decision, limit);
    }

    @GetMapping("/alerts/{id}")
    public AlertDetailResponse detail(@PathVariable long id) {
        return triageService.getAlertDetail(id)
                .orElseThrow(() -> new ResponseStatusException(HttpStatus.NOT_FOUND, "Alert not found"));
    }

    @PostMapping("/alerts/{id}/sar-draft")
    public SarDraftResponse draftSar(@PathVariable long id) {
        return triageService.generateSarDraft(id)
                .orElseThrow(() -> new ResponseStatusException(HttpStatus.NOT_FOUND, "Alert not found"));
    }

    @PostMapping("/alerts/{id}/disposition")
    public TransactionSummary disposition(@PathVariable long id, @Valid @RequestBody DispositionRequest req) {
        return triageService.recordDisposition(id, req)
                .orElseThrow(() -> new ResponseStatusException(HttpStatus.NOT_FOUND, "Alert not found"));
    }
}
